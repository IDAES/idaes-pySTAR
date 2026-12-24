from itertools import permutations, product
import logging
import math
from typing import List, Optional
import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.environ import Var, Constraint

# pylint: disable = no-name-in-module
from pystar.core.bigm_operators import BigmSampleBlock, BigmSampleBlockData
from pystar.core.expression_tree import ExpressionTree
from pystar.core.hull_operators import BaseOperatorData, HullSampleBlock
from pystar.core.relaxations import outer_approximation

LOGGER = logging.getLogger(__name__)
SUPPORTED_UNARY_OPS = ["square", "sqrt", "log", "exp"]
SUPPORTED_BINARY_OPS = ["sum", "diff", "mult", "div"]
# SUPPORTED_UNARY_OPS += ["exp_old", "exp_comp", "log_old", "log_comp"]
OPERATOR_WEIGHTS = {
    "sum": 1,
    "diff": 1,
    "mult": 1,
    "div": 2,
    "square": 1,
    "sqrt": 2,
    "log": 2,
    "exp": 2,
}
COMPLEX_OPERATORS = {"exp", "log", "sqrt", "div"}


# pylint: disable = logging-fstring-interpolation
class SymbolicRegressionModel(pyo.ConcreteModel):
    """Builds the symbolic regression model for a given data"""

    def __init__(
        self,
        *args,
        data: pd.DataFrame,
        input_columns: List[str],
        output_column: str,
        tree_depth: int,
        operators: Optional[list] = None,
        var_bounds: tuple = (-100, 100),
        constant_bounds: tuple = (-100, 100),
        eps: float = 1e-4,
        model_type: str = "bigm",
        mdl_version: str = "fgs",
        operands_eval: Optional[str] = None,
        tree_topology: Optional[str] = None,
        constant_rules: Optional[str] = None,
        exp_log_eval: Optional[str] = None,
        denominator_sign: str = "nonzero",
        **kwds,
    ):
        super().__init__(*args, **kwds)

        # Perform input data checks
        if tree_depth < 2:
            raise ValueError(f"tree_depth must be >= 2. Received {tree_depth}.")

        # All modeling options of one formulation: fgs (Fardis, Gooty and Sahinidis, default), klb
        # (Kim, Leyffer and Balaprakash, 2023) or cs (Cozad and Sahinidis, 2018). With fgs, the
        # individual options below, if given, replace those of fgs (e.g. for ablations); with klb
        # and cs they cannot be given. Cuts are not included (add_klb_cuts, add_cs_cuts)
        if mdl_version not in ("fgs", "klb", "cs"):
            raise ValueError(f"mdl_version: {mdl_version} is not recognized.")

        if mdl_version == "fgs":
            operands_eval = operands_eval or "fgs"
            tree_topology = tree_topology or "fgs"
            constant_rules = constant_rules or "fgs"
            exp_log_eval = exp_log_eval or "fgs"

        if mdl_version in ("klb", "cs"):
            modeling_options = {
                "operands_eval": operands_eval,
                "tree_topology": tree_topology,
                "constant_rules": constant_rules,
                "exp_log_eval": exp_log_eval,
            }
            given = [key for key, val in modeling_options.items() if val is not None]
            if given:
                raise ValueError(
                    f"mdl_version {mdl_version} sets all modeling options, so {given} "
                    "cannot also be given."
                )
            operands_eval = tree_topology = constant_rules = mdl_version
            exp_log_eval = "cs_klb"
        self.mdl_version = mdl_version

        # Value-defining constraints of the operands: fgs (Fardis, Gooty and Sahinidis, default),
        # klb (Kim, Leyffer and Balaprakash, 2023) or cs (Cozad and Sahinidis, 2018)
        if operands_eval not in ("fgs", "klb", "cs"):
            raise ValueError(f"operands_eval: {operands_eval} is not recognized.")
        if operands_eval != "fgs" and model_type != "bigm":
            raise ValueError(
                "operands_eval klb and cs are supported only with model_type bigm."
            )
        self.operands_eval = operands_eval

        # Tree-defining constraints: fgs (Fardis, Gooty and Sahinidis, default), klb (Kim,
        # Leyffer and Balaprakash, 2023) or cs (Cozad and Sahinidis, 2018). klb and cs have no
        # node activation variables delta_n, so select_node is the expression sum_o y[n, o]
        if tree_topology not in ("fgs", "klb", "cs"):
            raise ValueError(f"tree_topology: {tree_topology} is not recognized.")
        self.tree_topology = tree_topology

        # Constraints that remove redundant manipulations of constants: fgs (Fardis, Gooty and
        # Sahinidis, default), klb (Kim, Leyffer and Balaprakash, 2023), cs (Cozad and
        # Sahinidis, 2018) or none
        if constant_rules not in ("fgs", "klb", "cs", "none"):
            raise ValueError(f"constant_rules: {constant_rules} is not recognized.")
        self.constant_rules = constant_rules

        # Value-defining constraints of exp and log: fgs (Fardis, Gooty and Sahinidis, default)
        # or cs_klb (Cozad and Sahinidis, 2018, same in the code of Kim, Leyffer and
        # Balaprakash, 2023)
        if exp_log_eval not in ("fgs", "cs_klb"):
            raise ValueError(f"exp_log_eval: {exp_log_eval} is not recognized.")
        if exp_log_eval != "fgs" and model_type != "bigm":
            raise ValueError("exp_log_eval cs_klb is supported only with model_type bigm.")
        self.exp_log_eval = exp_log_eval

        # Division requires |denominator| >= sqrt(eps). By default each sample can
        # have either sign. The hull model also supports positive denominators
        # or a common sign across all samples at each division node.
        if denominator_sign not in ("nonzero", "positive", "consistent_among_samples"):
            raise ValueError(f"denominator_sign: {denominator_sign} is not recognized.")
        if denominator_sign != "nonzero" and model_type != "hull":
            raise ValueError(
                f"denominator_sign {denominator_sign} is supported only with model_type hull."
            )
        self.denominator_sign = denominator_sign

        # Check if the received operators are supported or not
        if operators is None:
            # If not specified, use all supported operators
            unary_operators = SUPPORTED_UNARY_OPS
            binary_operators = SUPPORTED_BINARY_OPS

        else:
            # Ensure that there are no duplicates in the list of operators
            if len(operators) != len(set(operators)):
                raise ValueError("Duplicates are present in the list of operators")

            unary_operators = []
            binary_operators = []
            for op in operators:
                if op in SUPPORTED_UNARY_OPS:
                    unary_operators.append(op)
                elif op in SUPPORTED_BINARY_OPS:
                    binary_operators.append(op)
                else:
                    raise ValueError(f"Operator {op} is not recognized!")

        if "div" in binary_operators and not 0 < eps <= 1:
            raise ValueError(f"Division requires 0 < eps <= 1. Received {eps}.")

        LOGGER.info(f"Using {unary_operators} unary operators.")
        LOGGER.info(f"Using {binary_operators} binary operators.")

        # Save a reference to the input and output data
        _col_name_map = {
            _name: f"x{index + 1}" for index, _name in enumerate(input_columns)
        }
        self.input_data_ref = data[input_columns].rename(columns=_col_name_map)
        self.output_data_ref = data[output_column]
        self._max_tree_depth = tree_depth
        self.var_bounds = pyo.Param(
            ["lb", "ub"],
            initialize={"lb": var_bounds[0], "ub": var_bounds[1]},
        )
        self.constant_bounds = pyo.Param(
            ["lb", "ub"],
            initialize={"lb": constant_bounds[0], "ub": constant_bounds[1]},
        )
        self.eps_value = pyo.Param(initialize=eps, domain=pyo.PositiveReals)
        self.min_tree_size = pyo.Param(
            initialize=1,
            mutable=True,
            within=pyo.PositiveIntegers,
            doc="Minimum number of active nodes in the tree",
        )
        self.max_tree_size = pyo.Param(
            initialize=2**tree_depth,
            mutable=True,
            within=pyo.PositiveIntegers,
            doc="Maximum number of active nodes in the tree",
        )

        # Define model sets
        # pylint: disable = no-member
        self.binary_operators_set = pyo.Set(initialize=binary_operators)
        self.unary_operators_set = pyo.Set(initialize=unary_operators)
        self.operators_set = self.binary_operators_set.union(self.unary_operators_set)
        self.operands_set = pyo.Set(initialize=list(_col_name_map.values()) + ["cst"])
        self.collective_operator_set = self.operators_set.union(self.operands_set)

        # pre_non_terminal_nodes_set: Set of nodes without the last two layers
        self.pre_non_terminal_nodes_set = pyo.RangeSet(2 ** (tree_depth - 2) - 1)
        self.non_terminal_nodes_set = pyo.RangeSet(2 ** (tree_depth - 1) - 1)
        self.terminal_nodes_set = pyo.RangeSet(
            2 ** (tree_depth - 1), 2**tree_depth - 1
        )
        self.nodes_set = self.non_terminal_nodes_set.union(self.terminal_nodes_set)

        # Lists of allowable operators
        self.sum_diff_set = self.binary_operators_set & {"sum", "diff"}  # A
        self.mult_div_set = self.binary_operators_set & {"mult", "div"}  # M

        # Cartesian products to get lists of pairs, triples of operators
        self.binary_op_pairs_set = [
            *product(self.sum_diff_set, repeat=2),
            *product(self.mult_div_set, repeat=2),
        ]  # B_pairs
        self.mult_div_triples_set = [*product(self.mult_div_set, repeat=3)]  # M_triples
        self.sum_diff_triples_set = [*product(self.sum_diff_set, repeat=3)]  # A_triples
        self.same_family_triples_set = (
            self.mult_div_triples_set + self.sum_diff_triples_set
        )  # B_triples

        # Build the expression model
        self._build_expression_tree_model()

        # Calculate the output value for each sample
        if model_type == "bigm":
            self.samples = BigmSampleBlock(self.input_data_ref.index.to_list())
        elif model_type == "hull":
            if denominator_sign == "consistent_among_samples" and "div" in binary_operators:
                # Sign of the denominator of division at node n, shared by all data points
                self.select_div_sign = Var(
                    self.non_terminal_nodes_set, ["pos", "neg"], domain=pyo.Binary
                )
                self.div_sign_assignment = Constraint(
                    self.non_terminal_nodes_set,
                    rule=lambda m, n: m.select_div_sign[n, "pos"] + m.select_div_sign[n, "neg"]
                    == m.select_operator[n, "div"],
                )
            self.samples = HullSampleBlock(self.input_data_ref.index.to_list())
        else:
            raise ValueError(f"model_type: {model_type} is not recognized.")

        # Build useful expressions
        self.sum_square_residual = pyo.Expression(
            expr=sum(self.samples[:].square_of_residual),
            doc="Evaluates the sum of square of errors across all samples",
        )

    @property
    def max_depth(self):
        """Returns the maximum possible depth of a tree"""
        return self._max_tree_depth

    @property
    def model_type(self):
        """Returns the type (bigm or hull) used to transform disjunctions"""
        first_sample_name = self.input_data_ref.iloc[0].name
        if isinstance(self.samples[first_sample_name], BigmSampleBlockData):
            return "bigm"

        return "hull"

    def _build_expression_tree_model(self):
        """Builds constraints that return a valid expression tree"""
        # Define variables
        # pylint: disable = attribute-defined-outside-init, not-an-iterable
        if self.tree_topology == "fgs":
            self.select_node = Var(
                self.nodes_set,
                domain=pyo.Binary,
                doc="If 1, an operator/operator is assigned to the node",
            )

            self.select_node[1].fix(1)  # Ensure that the root node is active

        self.select_operator = Var(
            self.nodes_set,
            self.collective_operator_set,
            domain=pyo.Binary,
            doc="Binary variable associated with the operator at each node",
        )
        self.constant_val = Var(self.nodes_set, doc="Constant values in the expression")

        # Binary and unary operators must not be chosen for terminal nodes
        for n in self.terminal_nodes_set:
            for op in self.operators_set:
                self.select_operator[n, op].fix(0)

        if self.constant_rules == "fgs":
            # Fardis, Gooty and Sahinidis: constant must only be present in the left node
            # (i.e., even-numbered nodes) or root node
            LOGGER.info("Fixing select_operator[2 n + 1, cst] variables to zero.")
            for n in self.non_terminal_nodes_set:
                self.select_operator[2 * n + 1, "cst"].fix(0)

        if self.constant_rules in ("klb", "cs"):
            # Kim, Leyffer and Balaprakash (2023), also applied to the Cozad and
            # Sahinidis (2018) rules in their code: no operation of two constants
            @self.Constraint(self.non_terminal_nodes_set)
            def constant_rule_siblings(blk, n):
                return (
                    blk.select_operator[2 * n, "cst"]
                    + blk.select_operator[2 * n + 1, "cst"]
                    <= 1
                )

        if self.constant_rules == "klb":
            # Kim, Leyffer and Balaprakash (2023)
            # A constant at a right child only if the parent is sum or mult
            @self.Constraint(self.non_terminal_nodes_set)
            def constant_rule_right_child(blk, n):
                return blk.select_operator[2 * n + 1, "cst"] <= sum(
                    blk.select_operator[n, op]
                    for op in ("sum", "mult")
                    if op in self.binary_operators_set
                )

        if self.constant_rules == "cs":
            # Cozad and Sahinidis (2018), as in the code of Kim, Leyffer and Balaprakash (2023)
            # No unary operation of a constant
            @self.Constraint(self.non_terminal_nodes_set)
            def constant_rule_unary(blk, n):
                return (
                    blk.select_operator[2 * n + 1, "cst"]
                    + sum(blk.select_operator[n, op] for op in self.unary_operators_set)
                    <= 1
                )

            # No x - cst and no x / cst
            @self.Constraint(
                self.non_terminal_nodes_set,
                [op for op in ("diff", "div") if op in self.binary_operators_set],
            )
            def constant_rule_right_child(blk, n, op):
                return (
                    blk.select_operator[2 * n + 1, "cst"] + blk.select_operator[n, op]
                    <= 1
                )

        # Begin constructing essential constraints
        if self.tree_topology == "fgs":
            # Fardis, Gooty and Sahinidis
            # If a node is active, then either an operator or an operand
            # must be chosen
            @self.Constraint(self.nodes_set)
            def active_node_active_operator(blk, n):
                return blk.select_node[n] == sum(
                    blk.select_operator[n, op] for op in self.collective_operator_set
                )

            # If a binary or unary operator is chosen, then right child must be present
            @self.Constraint(self.non_terminal_nodes_set)
            def right_child_presence(blk, n):
                return blk.select_node[2 * n + 1] == sum(
                    blk.select_operator[n, op] for op in self.operators_set
                )

            # If a binary operator is chosen, then left child must be present
            @self.Constraint(self.non_terminal_nodes_set)
            def left_child_presence(blk, n):
                return blk.select_node[2 * n] == sum(
                    blk.select_operator[n, op] for op in self.binary_operators_set
                )

        if self.tree_topology == "klb":
            # Kim, Leyffer and Balaprakash (2023), without the constraint that the tree has at
            # least one predictor. A node is active if an operator or operand is chosen
            @self.Expression(self.nodes_set)
            def select_node(blk, n):
                return sum(
                    blk.select_operator[n, op] for op in self.collective_operator_set
                )

            # At most one operator or operand at each node, and exactly one at the root node
            # (the root node is active)
            @self.Constraint(self.nodes_set)
            def active_node_active_operator(blk, n):
                if n == 1:
                    return blk.select_node[n] == 1
                return blk.select_node[n] <= 1

            # The right child is active if and only if a binary or unary operator is chosen
            @self.Constraint(self.non_terminal_nodes_set)
            def right_child_presence(blk, n):
                return blk.select_node[2 * n + 1] == sum(
                    blk.select_operator[n, op] for op in self.operators_set
                )

            # The left child is active if and only if a binary operator is chosen
            @self.Constraint(self.non_terminal_nodes_set)
            def left_child_presence(blk, n):
                return blk.select_node[2 * n] == sum(
                    blk.select_operator[n, op] for op in self.binary_operators_set
                )

        if self.tree_topology == "cs":
            # Cozad and Sahinidis (2018), without the constraint that the tree has at least one
            # predictor. A node is active if an operator or operand is chosen
            @self.Expression(self.nodes_set)
            def select_node(blk, n):
                return sum(
                    blk.select_operator[n, op] for op in self.collective_operator_set
                )

            # At most one operator or operand at each node (CS.1d), and exactly one at the root
            # node (the root node is active)
            @self.Constraint(self.nodes_set)
            def active_node_active_operator(blk, n):
                if n == 1:
                    return blk.select_node[n] == 1
                return blk.select_node[n] <= 1

            # If a binary or unary operator is chosen, then the right child is active (CS.1e)
            @self.Constraint(self.non_terminal_nodes_set)
            def right_child_presence(blk, n):
                return (
                    sum(blk.select_operator[n, op] for op in self.operators_set)
                    <= blk.select_node[2 * n + 1]
                )

            # If a binary operator is chosen, then the left child is active (CS.1f)
            @self.Constraint(self.non_terminal_nodes_set)
            def left_child_presence(blk, n):
                return (
                    sum(blk.select_operator[n, op] for op in self.binary_operators_set)
                    <= blk.select_node[2 * n]
                )

            # If an operand is chosen, then the right child is inactive (CS.1h)
            @self.Constraint(self.non_terminal_nodes_set)
            def right_child_absence(blk, n):
                return (
                    sum(blk.select_operator[n, op] for op in self.operands_set)
                    <= 1 - blk.select_node[2 * n + 1]
                )

            # If a unary operator or an operand is chosen, then the left child is inactive (CS.1g)
            @self.Constraint(self.non_terminal_nodes_set)
            def left_child_absence(blk, n):
                return (
                    sum(
                        blk.select_operator[n, op]
                        for op in self.unary_operators_set | self.operands_set
                    )
                    <= 1 - blk.select_node[2 * n]
                )

        # Set constant value to zero, if constant operator is not selected (fgs). With klb
        # and cs, the constant is only bounded
        cst_bin_var = {
            n: (self.select_operator[n, "cst"] if self.operands_eval == "fgs" else 1)
            for n in self.nodes_set
        }

        @self.Constraint(self.nodes_set)
        def constant_lb_con(blk, n):
            return blk.constant_bounds["lb"] * cst_bin_var[n] <= blk.constant_val[n]

        @self.Constraint(self.nodes_set)
        def constant_ub_con(blk, n):
            return blk.constant_val[n] <= blk.constant_bounds["ub"] * cst_bin_var[n]

        # The variables and constraints in this block help in avoiding solutions
        # where the constant values are near-zero.
        @self.Block()
        def non_zero_constant_value_blk(blk):
            blk.select_pos_val = Var(self.nodes_set, within=pyo.Binary)
            blk.select_neg_val = Var(self.nodes_set, within=pyo.Binary)
            blk.pos_constant_val = Var(self.nodes_set, within=pyo.NonNegativeReals)
            blk.neg_constant_val = Var(self.nodes_set, within=pyo.NonNegativeReals)

            @blk.Constraint(self.nodes_set)
            def choose_either_pos_or_neg_con(_, n):
                return (
                    blk.select_pos_val[n] + blk.select_neg_val[n]
                    == self.select_operator[n, "cst"]
                )

            @blk.Constraint(self.nodes_set)
            def calculate_constant_val(_, n):
                return (
                    blk.pos_constant_val[n] - blk.neg_constant_val[n]
                    == self.constant_val[n]
                )

            @blk.Constraint(self.nodes_set)
            def pos_lower_bound_con(_, n):
                return (
                    pyo.sqrt(self.eps_value) * blk.select_pos_val[n]
                    <= blk.pos_constant_val[n]
                )

            @blk.Constraint(self.nodes_set)
            def pos_upper_bound_con(_, n):
                return (
                    blk.pos_constant_val[n]
                    <= self.constant_bounds["ub"] * blk.select_pos_val[n]
                )

            @blk.Constraint(self.nodes_set)
            def neg_lower_bound_con(_, n):
                return (
                    pyo.sqrt(self.eps_value) * blk.select_neg_val[n]
                    <= blk.neg_constant_val[n]
                )

            @blk.Constraint(self.nodes_set)
            def neg_upper_bound_con(_, n):
                return (
                    blk.neg_constant_val[n]
                    <= -self.constant_bounds["lb"] * blk.select_neg_val[n]
                )

        self.non_zero_constant_value_blk.deactivate()

    # pylint: disable = attribute-defined-outside-init
    def add_objective(
        self,
        objective_type: str = "sse",
        penalty_type: str = "nodes",
        linearize_log_sse: bool = True,
    ):
        """Appends objective function to the model

        Parameters
        ----------
        objective_type : str, optional
            Choice of objective function. Supported objective functions are
            Sum of squares of errors: "sse"
            Bayesian Information Criterion: "bic", by default "sse"
        """
        self._objective_function_data = {
            "objective_type": objective_type,
            "penalty_type": penalty_type,
        }
        self._append_penalization_expressions(
            depth_vars_type=(
                penalty_type if penalty_type in ("depth", "depth_new") else None
            )
        )

        if objective_type in self.penalty_metrics:
            # This check holds true if the objective is sse or null, or one of the
            # penalization metrics: nodes, csts, operators, etc.
            self.cost_func = pyo.Objective(expr=self.penalty_metrics[objective_type])
            return

        # Define quantities needed in the definitions of model selection criteria
        self.num_data_pts = len(self.output_data_ref)
        # Defining an auxiliary variable for SSE for convenience
        # Note that y = y_data_1 is a valid/feasible expression. The SSE
        # value corresponding to this expression is used as an upper bound and
        # we use an epsilon as a lower bound to avoid log(0)
        sse_upper_bound = (
            (self.output_data_ref - self.output_data_ref.iloc[0]) ** 2
        ).sum()
        self.aux_var_sse = Var(
            within=pyo.NonNegativeReals,
            bounds=(self.eps_value, sse_upper_bound),
            doc="Auxiliary variable for sum of square of residuals",
        )

        self.compute_sse_value = Constraint(
            expr=self.aux_var_sse == self.eps_value + self.sum_square_residual,
            doc="Computes the value of sum of squares of errors",
        )

        if linearize_log_sse:
            # pylint: disable = no-member
            self.log_sse = pyo.Var(
                bounds=(
                    self.num_data_pts
                    * pyo.log(self.aux_var_sse.lb / self.num_data_pts),
                    self.num_data_pts
                    * pyo.log(self.aux_var_sse.ub / self.num_data_pts),
                ),
                doc="Auxiliary variable for log of sum of square of errors",
            )

            self.compute_log_sse_value = pyo.Constraint(
                expr=self.log_sse + self.num_data_pts * pyo.log(self.num_data_pts)
                == self.num_data_pts * pyo.log(self.aux_var_sse)
            )
        else:
            self.log_sse = pyo.Expression(
                expr=self.num_data_pts * pyo.log(self.aux_var_sse)
                - self.num_data_pts * pyo.log(self.num_data_pts)
            )

        penalty = self.penalty_metrics[penalty_type]
        self.complexity_metrics = pyo.Expression(
            ["bic", "aic", "hqic"],
            initialize={
                "bic": self.log_sse + pyo.log(self.num_data_pts) * penalty,
                "aic": self.log_sse + 2 * penalty,
                "hqic": self.log_sse
                + 2 * pyo.log(pyo.log(self.num_data_pts)) * penalty,
            },
        )

        if objective_type in self.complexity_metrics:
            # This check holds true for bic, aic, or hqic and for any penalty type
            self.cost_func = pyo.Objective(expr=self.complexity_metrics[objective_type])
            return

        # If the code reaches here, then the objective function must
        # be either "mse" or "aic_cor"
        if objective_type not in ("mse", "aic_cor"):
            raise ValueError(f"Unrecognized value {objective_type} for objective_type")

        # For both metrics, the maximum value of penalty is num_data_pts - 2
        self.is_penalty_value = Var(
            pyo.RangeSet(0, self.num_data_pts - 2),
            within=pyo.Binary,
            doc="If is_penalty_value[n] = 1, then penalty value = n",
        )
        self.compute_penalty_value = pyo.Constraint(
            expr=penalty
            == sum(n * self.is_penalty_value[n] for n in self.is_penalty_value)
        )
        self.select_unique_penalty_value = pyo.Constraint(
            expr=sum(self.is_penalty_value[:]) == 1
        )

        if objective_type == "aic_cor":
            coeffs = {
                i: 2 * i + 2 * i * (i + 1) / (self.num_data_pts - 1 - i)
                for i in range(self.num_data_pts - 1)
            }
            self.cost_func = pyo.Objective(
                expr=self.log_sse
                + sum(val * self.is_penalty_value[i] for i, val in coeffs.items())
            )
            return

        # The only remaining objective type is mse
        self.penalty_value_aux_sse = Var(
            self.is_penalty_value.index_set(),
            within=pyo.NonNegativeReals,
            doc="Auxiliary variable to linearize is_penalty_value * aux_var_sse",
        )

        @self.Constraint(self.is_penalty_value.index_set())
        def upper_bound_penalty_value_aux_sse(blk, i):
            return (
                blk.penalty_value_aux_sse[i]
                <= blk.aux_var_sse.ub * blk.is_penalty_value[i]
            )

        self.compute_penalty_value_aux_sse = Constraint(
            expr=sum(self.penalty_value_aux_sse[:]) == self.aux_var_sse
        )

        coeffs = {
            i: 1 / (self.num_data_pts - 1 - i) for i in range(self.num_data_pts - 1)
        }
        self.cost_func = pyo.Objective(
            expr=sum(val * self.penalty_value_aux_sse[i] for i, val in coeffs.items())
        )

    def _append_penalization_expressions(self, depth_vars_type: str | None = None):
        """Returns a dictionary of penalization terms"""
        penalty_metrics = {
            "sse": self.sum_square_residual,
            "null": 0,
            "nodes": sum(self.select_node.values()),
            "csts": sum(
                self.select_operator[n, "cst"] for n in self.nodes_set
            ),  # sum(self.select_operator[:, "cst"]) is equivalent but raises warning
            "operators": sum(
                self.select_operator[n, op]
                for n in self.nodes_set
                for op in self.operators_set
            ),
            "wtd_operators": sum(
                OPERATOR_WEIGHTS[op] * self.select_operator[n, op]
                for n in self.nodes_set
                for op in self.operators_set
            ),
            "complex_operators": sum(
                self.select_operator[n, op]
                for n in self.nodes_set
                for op in (self.operators_set & COMPLEX_OPERATORS)
            ),
        }
        penalty_metrics["operators_no_csts"] = (
            penalty_metrics["operators"] - penalty_metrics["csts"]
        )
        penalty_metrics["wtd_operators_no_csts"] = (
            penalty_metrics["wtd_operators"] - penalty_metrics["csts"]
        )

        if depth_vars_type == "depth":
            self.selected_depth_level = Var(within=pyo.NonNegativeReals)

            @self.Constraint(self.nodes_set)
            def compute_depth_level(blk, n):
                return (
                    blk.selected_depth_level
                    >= int(np.ceil(np.log2(n + 1))) * blk.select_node[n]
                )

            penalty_metrics["depth"] = self.selected_depth_level

        if depth_vars_type == "depth_new":
            self._add_depth_level_variables()
            penalty_metrics["depth_new"] = sum(self.select_depth.values())

        self.penalty_metrics = pyo.Expression(
            list(penalty_metrics), initialize=penalty_metrics
        )

    def _nonlinear_mse_or_aic_cor_objective(self):
        """Keeps the nonlinear penalty term in the regularized objective as it is."""
        # NOTE: Keeping this method temporarily until rigorous testing between
        # the nonlinear and linear versions is complete. If the nonlinear approach is
        # not beneficial, we can remove this method at that point.

        objective_type = self._objective_function_data["objective_type"]
        penalty_type = self._objective_function_data["penalty_type"]

        self.del_component(self.cost_func)
        self.del_component(self.compute_penalty_value)
        self.del_component(self.select_unique_penalty_value)

        if objective_type == "mse":
            self.del_component(self.upper_bound_penalty_value_aux_sse)
            self.del_component(self.compute_penalty_value_aux_sse)
            self.del_component(self.penalty_value_aux_sse)
            self.del_component(self.is_penalty_value)

            # Add constraint to ensure that the denominator of MSE is positive
            self.mse_complexity_limit = Constraint(
                expr=self.penalty_metrics[penalty_type] <= self.num_data_pts - 2,
            )

            # build MSE objective with complexity penalized
            self.mse = pyo.Objective(
                expr=self.aux_var_sse
                / (self.num_data_pts - 1 - self.penalty_metrics[penalty_type])
            )

        if objective_type == "aic_cor":
            self.del_component(self.is_penalty_value)

            # Add constraint to ensure that the denominator of AICc is positive
            self.aicc_complexity_limit = Constraint(
                expr=self.penalty_metrics[penalty_type] <= self.num_data_pts - 2,
            )

            # Build corrected AIC objective
            # Supported options: "nodes", "depth", "depth_new", "csts", "wtd_operators", "operators"
            penalty = self.penalty_metrics[penalty_type]
            self.aic_cor = pyo.Objective(
                expr=self.log_sse
                + penalty * 2
                + 2 * penalty * (penalty + 1) / (self.num_data_pts - penalty - 1)
            )

    def _add_depth_level_variables(self):
        """Defines new binary variables to track the depth"""
        # n_to_d_map: nodes to depth map; d_to_n_map: depth to nodes map
        n_to_d_map = {n: int(np.ceil(np.log2(n + 1))) for n in self.nodes_set}
        d_to_n_map = {
            d: list(range(2 ** (d - 1), 2**d)) for d in range(1, self.max_depth + 1)
        }

        self.select_depth = Var(
            pyo.RangeSet(self.max_depth),
            within=pyo.Binary,
            doc="Indicates whether a node at a depth level is selected",
        )

        @self.Constraint(self.select_depth.index_set())
        def ordering_select_depth_variables(blk, d):
            if d == 1:
                return Constraint.Skip

            return blk.select_depth[d] <= blk.select_depth[d - 1]

        @self.Constraint(self.select_depth.index_set())
        def select_nodes_based_on_depth(blk, d):
            return sum(blk.select_node[n] for n in d_to_n_map[d]) >= blk.select_depth[d]

        @self.Constraint(self.nodes_set)
        def suppress_nodes_based_on_depth(blk, n):
            return blk.select_node[n] <= blk.select_depth[n_to_d_map[n]]

    def add_same_operand_operation_cuts(self, use_unit_bound: bool = False):
        """Adds cuts to avoid expressions of type: x + x, x - x, x * x, x / x"""

        @self.Constraint(self.non_terminal_nodes_set, self.operands_set)
        def redundant_bin_op_same_operand(blk, n, op):
            if op == "cst":
                # Both child nodes cannot take a constant, so skip this case
                return Constraint.Skip

            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else blk.select_node[n]
            if ("square" not in blk.unary_operators_set
                and "mult" in blk.binary_operators_set):
                rhs += blk.select_operator[n, "mult"]

            # Do not choose the same operand for both the child nodes.
            return (
                blk.select_operator[2 * n, op] + blk.select_operator[2 * n + 1, op]
                <= rhs
            )

    def add_constant_operation_cuts(self, use_unit_bound: bool = False):
        """
        Adds constraints to remove expressions of categories 1, 2, 3.
        Letters A, B and C represent subtrees.

        Category 1 eliminates: cst +- (cst +- A),
        and cst */ (cst */ A).
        These constraints can be used only in the weak form,
        since both sub-expressions of n may include constants.

        Category 2 eliminates: (cst */ A) */ (cst */ B),
        and (cst +- A) +- (cst +- B).

        Category 3 eliminates: cst * (cst +- A)
        """

        @self.Constraint(self.pre_non_terminal_nodes_set, self.binary_op_pairs_set)
        def redundant_cst_operations_1(blk, n, op1, op2):
            # Category 1 eliminates: cst +- (cst +- A), and: cst */ (cst */ A).
            rhs = 1 if use_unit_bound else blk.select_node[n]
            return (
                blk.select_operator[2 * n, "cst"]
                + blk.select_operator[4 * n + 2, "cst"]
                <= 3 * rhs
                - blk.select_operator[n, op1]
                - blk.select_operator[2 * n + 1, op2]
            )

        @self.Constraint(self.pre_non_terminal_nodes_set, self.same_family_triples_set)
        def redundant_cst_operations_2(blk, n, op1, op2, op3):
            # Category 2 eliminates: (cst */ A) */ (cst */ B) and (cst +- A) +- (cst +- B).

            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else blk.select_node[n]

            return (
                blk.select_operator[4 * n + 2, "cst"]
                + blk.select_operator[4 * n, "cst"]
                <= 4 * rhs
                - blk.select_operator[n, op1]
                - blk.select_operator[2 * n, op2]
                - blk.select_operator[2 * n + 1, op3]
            )

        # NOTE: If the essential_op_set is empty, then the constraint
        # container will not have any constraints.
        essential_op_set = self.binary_operators_set & {"mult"}

        @self.Constraint(
            self.pre_non_terminal_nodes_set, self.sum_diff_set, essential_op_set
        )
        def redundant_cst_operations_3(blk, n, op1, _):
            # Category 3 eliminates: cst * (cst +- A)

            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else blk.select_node[n]

            return (
                blk.select_operator[4 * n + 2, "cst"]
                + blk.select_operator[2 * n, "cst"]
                <= 3 * rhs
                - blk.select_operator[n, "mult"]
                - blk.select_operator[2 * n + 1, op1]
            )

    def add_associative_operation_cuts(self, use_unit_bound: bool = False):
        """
        Adds cuts to remove associative operator combinations.
        A + B - C and A - (C - B) are equivalent, so remove latter
        A * (B / C) and A / (C / B) are semi-equivalent, so remove latter (the non-dominant)

        We remove the expression that Kim et. al (2023) retain,
        and we keep the one that they remove.

        Extended associative NOT added. They can prune a class of equivalent solutions with ordinary associative.
        (A/B)/(C/D) and (A*D)/(B*C) and (A/B)*(D/C) are semi-equivalent. 3rd already removed by associative
        (A-B)-(C-D) and (A+D)-(B+C) and (A-B)+(D-C) are semi-equivalent. 3rd already removed by associative.
        """
        op_list = []
        if {"sum", "diff"}.issubset(self.binary_operators_set):
            op_list += [("diff", "diff")]

        if {"mult", "div"}.issubset(self.binary_operators_set):
            op_list += [("div", "div")]

        @self.Constraint(self.pre_non_terminal_nodes_set, op_list)
        def redundant_associative_operations(blk, n, op1, op2):
            # A + B - C and A - (C - B) are semi-equivalent, so remove latter
            # A * (B / C) and A / (C / B) are semi-equivalent, so remove latter

            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else blk.select_node[n]

            return (
                blk.select_operator[n, op1] + blk.select_operator[2 * n + 1, op2] <= rhs
            )

    def add_similar_operation_cuts(self, use_unit_bound: bool = False):
        """
        In general prefer: 1) dominant expressions, i.e. with largest domains of sub-expressions
        2) expressions requiring fewer nodes/operators
        3) expressions not contradicting symmetry-breaking constraints

        Warning: some feasible solutions might be pruned due to bounds violation,
        same issue with associative operation constraints.

        exp(A) * exp(B) and exp(A + B) are equivalent, so remove former.
        exp(A) / exp(B) and exp(A - B) are equivalent, so remove former.

        square(A) * square(B) and square(A * B) are equivalent, so remove former.
        Prefer square(A) / square(B) over square(A / B). The replacement can violate
        the denominator bound when abs(B) >= sqrt(eps) but square(B) < sqrt(eps).

        sqrt(A) * sqrt(B) and sqrt(A * B) are semi-equivalent, so remove former (non-dominant).
        sqrt(A) / sqrt(B) and sqrt(A / B) are semi-equivalent, so remove former (non-dominant).

        log(A) + log(B) and log(A*B) are semi-equivalent, so remove former (non-dominant).
        log(A) - log(B) and log(A/B) are semi-equivalent, so remove former (non-dominant).
        Keep both log(A^2) and 2*log(A). (when abs operator is added, we will prune the former.)
        log(sqrt(A)) and 0.5*log(A) are equivalent, so remove former.

        """

        if {"mult", "sum"}.issubset(
            self.binary_operators_set
        ) and "exp" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_exp(blk, n):
                # exp(A) * exp(B) and exp(A + B) are equivalent, so remove former

                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "mult"]
                    + blk.select_operator[2 * n, "exp"]
                    + blk.select_operator[2 * n + 1, "exp"]
                    <= 2 * rhs
                )

        if {"div", "diff"}.issubset(
            self.binary_operators_set
        ) and "exp" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_exp_div(blk, n):
                # Replace exp(A) / exp(B) with exp(A - B).
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "div"]
                    + blk.select_operator[2 * n, "exp"]
                    + blk.select_operator[2 * n + 1, "exp"]
                    <= 2 * rhs
                )

        if "mult" in self.binary_operators_set and "square" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_square_mult(blk, n):
                # Replace square(A) * square(B) with square(A * B).
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "mult"]
                    + blk.select_operator[2 * n, "square"]
                    + blk.select_operator[2 * n + 1, "square"]
                    <= 2 * rhs
                )

        if "div" in self.binary_operators_set and "square" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_square_div(blk, n):
                # Replace square(A / B) with square(A) / square(B).
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "square"]
                    + blk.select_operator[2 * n + 1, "div"]
                    <= rhs
                )

        if "mult" in self.binary_operators_set and "sqrt" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_sqrt_mult(blk, n):
                # Replace sqrt(A) * sqrt(B) with sqrt(A * B).
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "mult"]
                    + blk.select_operator[2 * n, "sqrt"]
                    + blk.select_operator[2 * n + 1, "sqrt"]
                    <= 2 * rhs
                )

        if "div" in self.binary_operators_set and "sqrt" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_sqrt_div(blk, n):
                # Replace sqrt(A) / sqrt(B) with sqrt(A / B).
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "div"]
                    + blk.select_operator[2 * n, "sqrt"]
                    + blk.select_operator[2 * n + 1, "sqrt"]
                    <= 2 * rhs
                )

        if {"sum", "mult"}.issubset(
            self.binary_operators_set
        ) and "log" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_log(blk, n):
                # log(A) + log(B) and log(A*B) are equivalent, so remove former

                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "sum"]
                    + blk.select_operator[2 * n, "log"]
                    + blk.select_operator[2 * n + 1, "log"]
                    <= 2 * rhs
                )

        if {"diff", "div"}.issubset(
            self.binary_operators_set
        ) and "log" in self.unary_operators_set:

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_log_diff(blk, n):
                # log(A) - log(B) and log(A/B) are equivalent, so remove former

                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "diff"]
                    + blk.select_operator[2 * n, "log"]
                    + blk.select_operator[2 * n + 1, "log"]
                    <= 2 * rhs
                )

        if "mult" in self.binary_operators_set and {"sqrt", "log"}.issubset(
            self.unary_operators_set
        ):

            @self.Constraint(self.pre_non_terminal_nodes_set)
            def redundant_similar_operations_log_sqrt(blk, n):
                # log(sqrt(A)) and 0.5*log(A) are equivalent, so remove former.

                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "log"]
                    + blk.select_operator[2 * n + 1, "sqrt"]
                    <= rhs
                )

    def add_inverse_function_composition_cuts(self, use_unit_bound: bool = False):
        """
        Adds cuts to remove composition of inverse functions: exp(log(.)); square(sqrt(.))
        """
        # NOTE: ("sqrt", "square") models |A|, but we prune it
        op_list = [
            op
            for op in [*permutations(["exp", "log"]), *permutations(["square", "sqrt"])]
            if set(op).issubset(self.unary_operators_set)
        ]

        @self.Constraint(self.pre_non_terminal_nodes_set, op_list)
        def redundant_inv_func_comp_cuts(blk, n, op_1, op_2):
            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else blk.select_node[n]

            return (
                blk.select_operator[n, op_1] + blk.select_operator[2 * n + 1, op_2]
                <= rhs
            )

    def add_symmetry_breaking_cuts(
        self, sample_name=None, use_unit_bound: bool = False
    ):
        """Adds cuts to eliminate symmetrical trees from the model"""
        if sample_name is None:
            # If the sample is not specified, apply symmetry breaking
            # cuts to the first sample
            sample_name = self.input_data_ref.iloc[0].name

        self.samples[sample_name].add_symmetry_breaking_cuts(
            use_unit_bound=use_unit_bound
        )

    def add_klb_cuts(
        self,
        use_unit_bound: bool = True,
        redundancy: bool = True,
        symmetry: bool = True,
        version: str = "klb",
    ):
        """
        Adds the optional constraints of Kim, Leyffer and Balaprakash (2023) unchanged, as in their
        code (MINLP.jl, formulation Imp): redundancy=True and symmetry=True is their Imp-F, only
        redundancy Imp-R, only symmetry Imp-S. Their constant rules, also part of Imp-R, are the
        option constant_rules="klb" of the model. Their constraints have right-hand side 1, so
        use_unit_bound must be True.
        version="cs": the optional constraints of Cozad and Sahinidis (2018) in the code of Kim,
        Leyffer and Balaprakash (formulation Coz), i.e. the same without the associativity
        constraints (constant rules: constant_rules="cs"). Also add_cs_cuts.
        """
        if not use_unit_bound:
            raise ValueError("The cuts of Kim, Leyffer and Balaprakash (2023) have rhs 1.")
        if version not in ("klb", "cs"):
            raise ValueError(f"version: {version} is not recognized.")

        if redundancy:
            # No exp(log(x)) and no log(exp(x))
            if {"exp", "log"}.issubset(self.unary_operators_set):

                @self.Constraint(self.pre_non_terminal_nodes_set)
                def klb_redundant_exp_log(blk, n):
                    return (
                        blk.select_operator[n, "exp"]
                        + blk.select_operator[2 * n + 1, "log"]
                        <= 1
                    )

                @self.Constraint(self.pre_non_terminal_nodes_set)
                def klb_redundant_log_exp(blk, n):
                    return (
                        blk.select_operator[n, "log"]
                        + blk.select_operator[2 * n + 1, "exp"]
                        <= 1
                    )

        if redundancy and version == "klb":
            # Associativity: no A + (C - B) (kept: A - (B - C)) and no A * (C / B) (kept: A / (B / C))
            assoc_pairs = [
                pair
                for pair in [("sum", "diff"), ("mult", "div")]
                if set(pair).issubset(self.binary_operators_set)
            ]

            @self.Constraint(self.pre_non_terminal_nodes_set, assoc_pairs)
            def klb_redundant_associative_operations(blk, n, op_1, op_2):
                return (
                    blk.select_operator[n, op_1] + blk.select_operator[2 * n + 1, op_2]
                    <= 1
                )

        if symmetry:
            # Left child >= right child of + and * at the first data point
            if self.model_type != "bigm":
                raise ValueError("add_klb_cuts with symmetry is supported only with model_type bigm.")
            val_node = self.samples[self.input_data_ref.iloc[0].name].val_node
            vlb, vub = self.var_bounds["lb"], self.var_bounds["ub"]
            symmetric_operators = [
                op for op in ["sum", "mult"] if op in self.binary_operators_set
            ]

            @self.Constraint(self.non_terminal_nodes_set)
            def klb_symmetry_breaking(blk, n):
                return val_node[2 * n] - val_node[2 * n + 1] >= (vlb - vub) * (
                    1 - sum(blk.select_operator[n, op] for op in symmetric_operators)
                )

    def add_cs_cuts(
        self, use_unit_bound: bool = True, redundancy: bool = True, symmetry: bool = True
    ):
        """Optional constraints of Cozad and Sahinidis (2018) as in the code of Kim, Leyffer and
        Balaprakash (2023): add_klb_cuts with version="cs" (Coz-F, Coz-R, Coz-S)"""
        self.add_klb_cuts(
            use_unit_bound=use_unit_bound,
            redundancy=redundancy,
            symmetry=symmetry,
            version="cs",
        )

    def add_implication_cuts(self, use_unit_bound: bool = False):
        """
        Adds cuts to avoid certain combinations of operators based on the input data
        """
        # Avoid division by zero
        near_zero_operands, negative_operands = _get_operand_domains(
            data=self.input_data_ref, tol=pyo.value(self.eps_value)
        )

        # pylint: disable = logging-fstring-interpolation
        if len(near_zero_operands) > 0 and "div" in self.binary_operators_set:
            LOGGER.info(
                f"Data for operands {near_zero_operands} is close to zero. "
                f"Adding cuts to prevent division with these operands."
            )

            @self.Constraint(self.non_terminal_nodes_set, near_zero_operands)
            def implication_cuts_div_operator(blk, n, op):
                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "div"] + blk.select_operator[2 * n + 1, op]
                    <= rhs
                )

        if len(negative_operands) > 0 and "sqrt" in self.unary_operators_set:
            LOGGER.info(
                f"Data for operands {negative_operands} is negative. "
                f"Adding cuts to prevent sqrt of these operands."
            )

            @self.Constraint(self.non_terminal_nodes_set, negative_operands)
            def implication_cuts_sqrt_operator(blk, n, op):
                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "sqrt"] + blk.select_operator[2 * n + 1, op]
                    <= rhs
                )

        non_positive_operands = list(set(near_zero_operands + negative_operands))
        if len(non_positive_operands) > 0 and "log" in self.unary_operators_set:
            LOGGER.info(
                f"Data for operands {non_positive_operands} is non-positive. "
                f"Adding cuts to prevent log of these operands."
            )

            @self.Constraint(self.non_terminal_nodes_set, non_positive_operands)
            def implication_cuts_log_operator(blk, n, op):
                # RHS is either 1 or delta_n
                rhs = 1 if use_unit_bound else blk.select_node[n]

                return (
                    blk.select_operator[n, "log"] + blk.select_operator[2 * n + 1, op]
                    <= rhs
                )

    def add_partial_sampling(self, dataset: pd.DataFrame):
        """
        For a set of external (non-training) samples, creates val_node variables
        and adds sqrt non-negativity, sqrt parent non-negativity, div avoid-zero,
        and log avoid-zero constraints. The dataset columns must match the
        internally renamed input columns (x1, x2, ...).
        """
        sample_indices = dataset.index.to_list()
        vlb = self.var_bounds["lb"]

        # Rename dataset columns to match internal names (x1, x2, ...)
        # regardless of what column names the CSV was saved with
        internal_cols = self.input_data_ref.columns.tolist()  # ['x1', 'x2', ...]
        dataset = dataset.iloc[:, : len(internal_cols)].copy()
        dataset.columns = internal_cols

        # Create val_node variables for the partial samples
        # pylint: disable = attribute-defined-outside-init
        self.partial_val_node = pyo.Var(
            sample_indices,
            self.nodes_set,
            bounds=(self.var_bounds["lb"], self.var_bounds["ub"]),
            doc="Value at each node for partial samples",
        )

        # Value-bounding constraints (mirrors BigmSampleBlock value_upper/lower_bound_constraint)
        @self.Constraint(sample_indices, self.nodes_set)
        def partial_value_upper_bound_constraint(blk, s, n):
            data = dataset.loc[s]
            return blk.partial_val_node[s, n] <= blk.constant_val[n] + sum(
                data[op] * blk.select_operator[n, op]
                for op in blk.operands_set
                if op != "cst"
            ) + blk.var_bounds["ub"] * sum(
                blk.select_operator[n, op] for op in blk.operators_set
            )

        @self.Constraint(sample_indices, self.nodes_set)
        def partial_value_lower_bound_constraint(blk, s, n):
            data = dataset.loc[s]
            return blk.partial_val_node[s, n] >= blk.constant_val[n] + sum(
                data[op] * blk.select_operator[n, op]
                for op in blk.operands_set
                if op != "cst"
            ) + blk.var_bounds["lb"] * sum(
                blk.select_operator[n, op] for op in blk.operators_set
            )

        if "sqrt" in self.unary_operators_set:

            @self.Constraint(sample_indices, self.non_terminal_nodes_set)
            def partial_sqrt_non_negativity_constraint(blk, s, n):
                return (
                    blk.partial_val_node[s, 2 * n + 1]
                    >= (1 - blk.select_operator[n, "sqrt"]) * vlb
                )

            @self.Constraint(sample_indices, self.non_terminal_nodes_set)
            def partial_sqrt_non_negativity_constraint_parent(blk, s, n):
                return (
                    blk.partial_val_node[s, n]
                    >= (1 - blk.select_operator[n, "sqrt"]) * vlb
                )

        if "div" in self.binary_operators_set:

            @self.Constraint(sample_indices, self.non_terminal_nodes_set)
            def partial_div_avoid_zero_constraint(blk, s, n):
                return (
                    blk.partial_val_node[s, 2 * n + 1] ** 2
                    >= blk.select_operator[n, "div"] - 1 + blk.eps_value
                )

        if "log" in self.unary_operators_set:

            @self.Constraint(sample_indices, self.non_terminal_nodes_set)
            def partial_log_avoid_zero_constraint(blk, s, n):
                return (
                    blk.select_operator[n, "log"] * blk.partial_val_node[s, 2 * n + 1]
                    >= blk.select_operator[n, "log"] - 1 + blk.eps_value
                )

    def constrain_max_tree_size(self, size: int):
        """Adds a constraint to constrain the maximum size of the tree"""
        self.max_tree_size = size

        # If the constraint exists, then updating the parameter value is sufficient
        # pylint: disable = attribute-defined-outside-init
        if not hasattr(self, "max_tree_size_constraint"):
            self.max_tree_size_constraint = Constraint(
                expr=sum(self.select_node[n] for n in self.nodes_set)
                <= self.max_tree_size
            )

    def constrain_min_tree_size(self, size: int):
        """Adds a constraint to constrain the minimum size of the tree"""
        self.min_tree_size = size

        # If the constraint exists, then updating the parameter value is sufficient
        # pylint: disable = attribute-defined-outside-init
        if not hasattr(self, "min_tree_size_constraint"):
            self.min_tree_size_constraint = Constraint(
                expr=sum(self.select_node[n] for n in self.nodes_set)
                >= self.min_tree_size
            )

    def constrain_sse(self, sse_max: float, relative_tolerance: float = 0.0):
        """Adds a constraint to set an upper bound on SSE"""
        self.max_sse = sse_max
        self.sse_relative_tolerance = relative_tolerance

        if not hasattr(self, "sse_constraint"):
            self.max_sse_constraint = Constraint(
                expr=self.sum_square_residual
                <= self.max_sse + self.max_sse * self.sse_relative_tolerance
            )

    def relax_integrality_constraints(self):
        """Relaxes integrality requirement on all binary variables"""
        if self.tree_topology == "fgs":  # klb and cs have no variables select_node
            self.select_node.domain = pyo.UnitInterval
        self.select_operator.domain = pyo.UnitInterval
        if hasattr(self, "select_div_sign"):
            self.select_div_sign.domain = pyo.UnitInterval

    def add_integrality_constraints(self):
        """Adds integrality requirement on node and operator variables"""
        if self.tree_topology == "fgs":  # klb and cs have no variables select_node
            self.select_node.domain = pyo.Binary
        self.select_operator.domain = pyo.Binary
        if hasattr(self, "select_div_sign"):
            self.select_div_sign.domain = pyo.Binary

    def relax_nonconvex_constraints(self):
        """Convexifies all non-convex nonlinear constraints"""
        if self.model_type == "bigm":
            raise ValueError(
                "Model type should be hull. MINLP cannot be convexified "
                "if big-m constraints are used."
            )

        # Relax only active blocks, i.e. disjuncts with feasible domains
        for blk in self.component_data_objects(pyo.Block):
            if isinstance(blk, BaseOperatorData):
                blk.construct_convex_relaxation()

        # Relax the shared sign binaries so that the PnP pool holds each tree once
        if hasattr(self, "select_div_sign"):
            self.select_div_sign.domain = pyo.UnitInterval

        # Relax log_sse = n * log(aux_var_sse / n) of the regularized objectives (bic, aic, ...)
        if isinstance(self.find_component("compute_log_sse_value"), Constraint):
            self._relax_log_sse()

    def _relax_log_sse(self):
        """Replaces log_sse = n * log(aux_var_sse / n) with its secant, a linear underestimator
        of the concave log over the bounds of aux_var_sse. log_sse is minimized, so the
        tangents (overestimators) do not affect the relaxation and are omitted"""
        num_data_pts = self.num_data_pts
        self.compute_log_sse_value.deactivate()
        self.log_sse_relaxation = pyo.Block()
        outer_approximation(
            blk=self.log_sse_relaxation,
            x=self.aux_var_sse,
            y=self.log_sse,
            func=lambda x: num_data_pts * math.log(x / num_data_pts),
            derivative=lambda x: num_data_pts / x,
            inverse=lambda y: num_data_pts * math.exp(y / num_data_pts),
            func_type="concave",
            num_tangents=0,
            x_interval=(pyo.value(self.aux_var_sse.lb), pyo.value(self.aux_var_sse.ub)),
        )

    def get_selected_operators(self):
        """
        Returns the list of selected nodes along with the selected
        operator at that node
        """
        return [op for op, val in self.select_operator.items() if val.value > 0.95]

    def selected_tree_to_expression(self):
        """Returns the optimal expression as a string"""
        selected_op = self.get_selected_operators()
        et = ExpressionTree(selected_op)
        et.cst_values = {
            n: self.constant_val[n].value for n, op in selected_op if op == "cst"
        }
        return et

    def get_parity_plot_data(self):
        """Returns a DataFrame containing actual outputs and predicted outputs"""
        results = pd.DataFrame()
        results["sim_data"] = self.output_data_ref

        if self.model_type == "bigm":
            results["prediction"] = [
                self.samples[s].val_node[1].value for s in self.samples
            ]
        else:
            results["prediction"] = [
                self.samples[s].node[1].val_node.value for s in self.samples
            ]

        results["square_of_error"] = [
            self.samples[s].square_of_residual.expr() for s in self.samples
        ]

        return results

    def compute_r2(self):
        """Returns the R2 value for the expression"""
        data = self.get_parity_plot_data()

        if all(data["prediction"].isna()):
            # It is likely that the model is not solved, so there are nans
            LOGGER.warning(
                "Predicted values are not numbers. Model is likely not solved."
            )
            return None

        mean_sim_data = data["sim_data"].mean()
        return 1 - float(
            data["square_of_error"].sum()
            / ((data["sim_data"] - mean_sim_data) ** 2).sum()
        )


def _get_operand_domains(data: pd.DataFrame, tol: float):
    near_zero_operands = []
    negative_operands = []

    for op in data.columns:
        if (abs(data[op]) < tol).any():
            near_zero_operands.append(op)

        if (data[op] < 0).any():
            negative_operands.append(op)

    return near_zero_operands, negative_operands
