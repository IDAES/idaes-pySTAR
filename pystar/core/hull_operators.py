"""
This module contains all the supported operator models
for symbolic regression.
"""

import logging
import pandas as pd
from pyomo.core.base.block import BlockData, declare_custom_block
from pyomo.environ import Var, Constraint
import pyomo.environ as pyo
from pyomo.contrib.fbbt.fbbt import fbbt
from pyomo.common.errors import InfeasibleConstraintException

from pystar.core.relaxations import mccormick_envelopes, outer_approximation

LOGGER = logging.getLogger(__name__)


@declare_custom_block("BaseOperator", rule="build")
class BaseOperatorData(BlockData):
    """Base class for defining operator models"""

    _is_unary_operator = False
    _define_aux_var_right = False

    @property
    def symbolic_regression_model(self):
        """Returns a pointer to the symbolic regression model"""
        return self._bin_var_ref.parent_block()

    @property
    def operator_binary(self):
        """Returns the binary variable associated with the operator"""
        return self._bin_var_ref

    # pylint: disable = attribute-defined-outside-init, unused-argument
    def build(self, *args, bin_var: Var):
        """rule for constructing operator blocks"""
        srm = bin_var.parent_block()  # Symbolic regression model
        lb = srm.var_bounds["lb"]
        ub = srm.var_bounds["ub"]
        eps = srm.eps_value

        # Declare auxiliary variables
        self._bin_var_ref = bin_var  # Store a reference to the binary var
        self.val_node = Var(doc="Node value", bounds=(lb, ub))
        self.val_left_node = Var(doc="Left child value", bounds=(lb, ub))
        self.val_right_node = Var(doc="Right child value", bounds=(lb, ub))

        if self._is_unary_operator:
            # For unary operators, left node must not be chosen
            # First change the bounds to remove warnings in case 0 is not in var_bounds
            self.val_left_node.setlb(0)
            self.val_left_node.setub(0)
            self.val_left_node.fix(0)

        if self._define_aux_var_right:
            # Declare an auxiliary variable (ranging between 0 and 1) for operators with singularity issue
            self.aux_var_right = Var(
                doc="Auxiliary variable for the right child",
                bounds=(max(eps, lb), ub),  # Selected state: argument >= eps; the inactive state (1) is added after FBBT
            )

            # Ensure that aux_var_right = (val_right_node if bin_var = 1 else 1)
            # If bin_var = 0, then val_right_node = 0 and thus aux_var_right = 1
            self.calculate_aux_var_right = Constraint(
                expr=self.aux_var_right == self.val_right_node + 1 - bin_var
            )

        # Add operator-specific constraints
        binary_lb, binary_ub = bin_var.bounds
        try:
            self.build_operator_model()

        # We reach the following block if the domain of a disjunct is infeasible after fbbt
        # In that case, eliminate the disjunct
        except InfeasibleConstraintException:

            # If bin_var = 1, do not disable the operator block
            if (bin_var.fixed and pyo.value(bin_var) != 0) or binary_lb > 0:
                raise

            # Disable the disjunct/operator
            # Fix disjunction variable to 0
            bin_var.setlb(binary_lb)
            bin_var.setub(binary_ub)
            bin_var.fix(0)

            # Fix continuous variables to 0
            for name in ("val_node", "val_left_node", "val_right_node", "aux_var_right"):
                var = getattr(self, name, None)
                if var is not None:
                    value = 1 if name == "aux_var_right" else 0
                    var.setlb(value)
                    var.setub(value)
                    var.fix(value)
            
            self.evaluate_val_node.deactivate()

        except NotImplementedError:
            LOGGER.warning("Operator-specific model constraints are not implemented.")

    def build_operator_model(self):
        """Adds operator-specific constraints"""
        raise NotImplementedError("Operator-specific model is not implemented")

    # pylint: disable = no-member, attribute-defined-outside-init
    def add_bound_constraints(self, val_left_node=True, val_right_node=True):
        """Adds bound constraints on val_node variable"""
        bin_var = self._bin_var_ref

        self.node_val_lb_con = Constraint(
            expr=self.val_node.lb * bin_var <= self.val_node
        )
        self.node_val_ub_con = Constraint(
            expr=self.val_node <= self.val_node.ub * bin_var
        )

        if val_left_node:
            self.left_node_val_lb_con = Constraint(
                expr=self.val_left_node.lb * bin_var <= self.val_left_node
            )
            self.left_node_val_ub_con = Constraint(
                expr=self.val_left_node <= self.val_left_node.ub * bin_var
            )

        if val_right_node:
            self.right_node_val_lb_con = Constraint(
                expr=self.val_right_node.lb * bin_var <= self.val_right_node
            )
            self.right_node_val_ub_con = Constraint(
                expr=self.val_right_node <= self.val_right_node.ub * bin_var
            )

        if self._define_aux_var_right:
            aux = self.aux_var_right
            lb, ub = aux.bounds  # Capture the tightened numerical bounds.

            self.aux_var_right_lb_con = Constraint(
                expr=1 + (lb - 1) * bin_var <= aux
            )
            self.aux_var_right_ub_con = Constraint(
                expr=aux <= 1 + (ub - 1) * bin_var
            )

    def widen_bounds_to_include_zero(self):
        """
        Widen domain of disaggregated variables to include zero.
        Widen domain of auxiliary variable include one.
        """
        for var in (
            self.val_node,
            self.val_left_node,
            self.val_right_node,
        ):
            var.setlb(min(0, var.lb))
            var.setub(max(0, var.ub))

        if self._define_aux_var_right:
            var = self.aux_var_right
            var.setlb(min(1, var.lb))
            var.setub(max(1, var.ub))

    def construct_convex_relaxation(self):
        """Constructs a convex relaxation of the model"""
        raise NotImplementedError("Convex relaxation is not supported")

    @staticmethod
    def compute_node_value(left_child, right_child):
        """Helper function to evaluate the value for a given operator"""
        raise NotImplementedError("Helper function is not implemented")


# pylint: disable = attribute-defined-outside-init, missing-class-docstring
@declare_custom_block("SumOperator", rule="build")
class SumOperatorData(BaseOperatorData):

    def build_operator_model(self):
        self.evaluate_val_node = Constraint(
            expr=self.val_node == self.val_left_node + self.val_right_node
        )
        self.add_bound_constraints()
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        # Operator model is convex by default, so return.
        pass

    @staticmethod
    def compute_node_value(left_child, right_child):
        return left_child + right_child


@declare_custom_block("DiffOperator", rule="build")
class DiffOperatorData(BaseOperatorData):

    def build_operator_model(self):
        self.evaluate_val_node = Constraint(
            expr=self.val_node == self.val_left_node - self.val_right_node
        )
        self.add_bound_constraints()
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        # Operator model is convex by default, so return.
        pass

    @staticmethod
    def compute_node_value(left_child, right_child):
        return left_child - right_child


@declare_custom_block("MultOperator", rule="build")
class MultOperatorData(BaseOperatorData):

    def build_operator_model(self):
        self.evaluate_val_node = Constraint(
            expr=self.val_node == self.val_left_node * self.val_right_node
        )
        # Save the intervals of the factors for relaxation
        self._tightened_interval = (self.val_left_node.bounds, self.val_right_node.bounds)
        self.add_bound_constraints()
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
             
        self.evaluate_val_node.deactivate()

        mccormick_envelopes(
            blk=self,
            z=self.val_node,
            x=self.val_left_node,
            y=self.val_right_node,
            disjunct_var=self._bin_var_ref,
            x_bounds=self._tightened_interval[0],
            y_bounds=self._tightened_interval[1],
        )

    @staticmethod
    def compute_node_value(left_child, right_child):
        return left_child * right_child


@declare_custom_block("DivOperator", rule="build")
class DivOperatorData(BaseOperatorData):

    @property
    def _define_aux_var_right(self):
        # The auxiliary variable mu = v_{i,2n+1} + 1 - y is used only by the positive formulation
        return self.symbolic_regression_model.denominator_sign == "positive"

    def build_operator_model(self):
        srm = self.symbolic_regression_model
        bin_var = self._bin_var_ref
        sqrt_eps = pyo.value(srm.eps_value) ** 0.5

        if self._define_aux_var_right:
            self.val_right_node.setlb(max(0, self.val_right_node.lb))
            denominator = self.aux_var_right
        else:
            denominator = self.val_right_node

        self.evaluate_val_node = Constraint(
            expr=self.val_node * denominator == self.val_left_node
        )

        # When only one sign is possible, enforce |denominator| >= sqrt(eps) before FBBT
        if denominator.lb > -sqrt_eps:
            denominator.setlb(max(sqrt_eps, denominator.lb))
        elif denominator.ub < sqrt_eps:
            denominator.setub(min(-sqrt_eps, denominator.ub))

        if denominator.lb > denominator.ub:
            raise InfeasibleConstraintException("The denominator interval is empty.")

        fbbt(self.evaluate_val_node)
        # Save the tightened intervals of the denominator and the quotient for relaxation
        self._tightened_interval = denominator.bounds
        self._val_node_interval = self.val_node.bounds

        if srm.denominator_sign == "nonzero":
            self.denominator_domain = Constraint(
                expr=denominator**2 >= bin_var - 1 + srm.eps_value
            )

        elif srm.denominator_sign == "consistent_among_samples":
            n = bin_var.index()[0]
            sign_pos = srm.select_div_sign[n, "pos"]
            sign_neg = srm.select_div_sign[n, "neg"]
            lb, ub = denominator.bounds

            if lb >= sqrt_eps:
                sign_neg.fix(0)
            elif ub <= -sqrt_eps:
                sign_pos.fix(0)
            else:
                self.denominator_lb_con = Constraint(
                    expr=sqrt_eps * sign_pos + lb * sign_neg <= denominator
                )
                self.denominator_ub_con = Constraint(
                    expr=denominator <= ub * sign_pos - sqrt_eps * sign_neg
                )

        self.add_bound_constraints()
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
        
        self.evaluate_val_node.deactivate()

        if self.symbolic_regression_model.denominator_sign == "nonzero":
            self.denominator_domain.deactivate()

        # For positive division, aux_var_right - 1 + bin_var equals val_right_node
        mccormick_envelopes(
            blk=self,
            z=self.val_left_node,
            x=self.val_node,
            y=self.val_right_node,
            disjunct_var=self._bin_var_ref,
            x_bounds=self._val_node_interval,
            y_bounds=self._tightened_interval,
        )

    @staticmethod
    def compute_node_value(left_child, right_child):
        return left_child / right_child


# pylint: disable = no-member
@declare_custom_block("SquareOperator", rule="build")
class SquareOperatorData(BaseOperatorData):
    _is_unary_operator = True

    def build_operator_model(self):
        # Evaluate the value at the node
        self.evaluate_val_node = Constraint(
            expr=self.val_node == self.val_right_node * self.val_right_node
        )
        # Tighten the bounds
        fbbt(self.evaluate_val_node)

        # Save the tightened interval for relaxation
        self._tightened_interval = self.val_right_node.bounds

        # For unary operator, left node is fixed to zero.
        self.add_bound_constraints(val_left_node=False)

        # Consider the inactive state of the disjunct, when disaggregated variables are zero
        # Widen the bounds to include zero
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
        
        self.evaluate_val_node.deactivate()

        outer_approximation(
            blk=self,
            x=self.val_right_node,
            y=self.val_node,
            func=lambda x: x**2,
            derivative=lambda x: 2 * x,
            inverse=lambda y: pyo.sqrt(y),
            func_type="convex",
            num_tangents=5,
            points="uniform_x",
            y_interval=(
                (
                    0
                    if self.val_right_node.lb <= 0 <= self.val_right_node.ub
                    else min(self.val_right_node.lb**2, self.val_right_node.ub**2)
                ),
                max(self.val_right_node.lb**2, self.val_right_node.ub**2),
            ),
            disjunct_var=self._bin_var_ref,
            x_interval = self._tightened_interval,
        )

    @staticmethod
    def compute_node_value(_, right_child):
        return right_child**2


@declare_custom_block("SqrtOperator", rule="build")
class SqrtOperatorData(BaseOperatorData):
    _is_unary_operator = True

    def build_operator_model(self):
        self.evaluate_val_node = Constraint(
            expr=self.val_node == pyo.sqrt(self.val_right_node)
        )
        fbbt(self.evaluate_val_node)
        # Save the tightened interval for relaxation
        self._tightened_interval = self.val_right_node.bounds

        self.add_bound_constraints(val_left_node=False)
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
        
        self.evaluate_val_node.deactivate()

        outer_approximation(
            blk=self,
            x=self.val_right_node,
            y=self.val_node,
            func=lambda x: pyo.sqrt(x),
            derivative=lambda x: 1 / (2 * pyo.sqrt(x)),
            inverse=lambda y: y**2,
            func_type="concave",
            num_tangents=5,
            points="uniform_x",
            y_interval=None,
            disjunct_var=self._bin_var_ref,
            x_interval=self._tightened_interval,
        )

    @staticmethod
    def compute_node_value(_, right_child):
        return pyo.sqrt(right_child)


@declare_custom_block("ExpOperator", rule="build")
class ExpOperatorData(BaseOperatorData):
    _is_unary_operator = True

    def build_operator_model(self):
        # If the operator is not chosen, then val_right_node = 0,
        # exp(val_right_node) = 1. So, we add (bin_var - 1) to make the
        # expression evaluate to zero.
        # Built first, so that it exists if the domain is infeasible.
        self.evaluate_val_node = Constraint(
            expr=self.val_node == pyo.exp(self.val_right_node) + self._bin_var_ref - 1
        )

        if self.val_node.ub <= 0:
            raise InfeasibleConstraintException(
                "The exponential output must be strictly positive."
            )

        self.val_node.setlb(max(0, self.val_node.lb))

        # To avoid numerical issues, we do not let the lower bound of the
        # argument of the exp function go below -10
        self.val_right_node.setlb(max(-10, self.val_right_node.lb))

        self.val_right_node.setub(
            min(
                self.val_right_node.ub,
                max(0, pyo.log(self.val_node.ub)),
            )
        )

        fbbt(self.evaluate_val_node)

        # If exp is selected: the argument is at most log of the output upper bound
        ub_val_right_node = min(self.val_right_node.ub, pyo.log(self.val_node.ub))
        if ub_val_right_node < self.val_right_node.lb:
            raise InfeasibleConstraintException(
                "The exponential argument interval is empty."
            )
        self.val_right_node.setub(ub_val_right_node)
        
        # If exp is selected: the output is at least exp of the argument lower bound
        self.val_node.setlb(max(self.val_node.lb, pyo.exp(self.val_right_node.lb)))
        
        # Save the tightened interval for relaxation
        self._tightened_interval = self.val_right_node.bounds

        self.add_bound_constraints(val_left_node=False)
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
        
        self.evaluate_val_node.deactivate()

        outer_approximation(
            blk=self,
            x=self.val_right_node,
            y=self.val_node,
            func=lambda x: pyo.exp(x),
            derivative=lambda x: pyo.exp(x),
            inverse=lambda y: pyo.log(y),
            func_type="convex",
            num_tangents=5,
            points="uniform_x",
            y_interval=None,
            disjunct_var=self._bin_var_ref,
            x_interval = self._tightened_interval,
        )

    @staticmethod
    def compute_node_value(_, right_child):
        return pyo.exp(right_child)


@declare_custom_block("LogOperator", rule="build")
class LogOperatorData(BaseOperatorData):
    _is_unary_operator = True
    _define_aux_var_right = True

    def build_operator_model(self):

        self.val_right_node.setlb(max(0, self.val_right_node.lb))
        
        # If the operator is not selected, aux_var_right = 1, so log vanishes
        self.evaluate_val_node = Constraint(
            expr=self.val_node == pyo.log(self.aux_var_right)
        )
        fbbt(self.evaluate_val_node)
        # Save the tightened interval for relaxation
        self._tightened_interval = self.aux_var_right.bounds

        self.add_bound_constraints(val_left_node=False)
        self.widen_bounds_to_include_zero()

    def construct_convex_relaxation(self):
        if not self.evaluate_val_node.active:
            return
        
        self.evaluate_val_node.deactivate()

        outer_approximation(
            blk=self,
            x=self.aux_var_right,
            y=self.val_node,
            func=lambda x: pyo.log(x),
            derivative=lambda x: 1 / x,
            inverse=lambda y: pyo.exp(y),
            func_type="concave_aux",
            num_tangents=5,
            points="uniform_x",
            y_interval=None,
            disjunct_var=self._bin_var_ref,
            x_interval= self._tightened_interval,
        )

    @staticmethod
    def compute_node_value(_, right_child):
        return pyo.log(right_child)


OPERATOR_MODELS = {
    "sum": SumOperator,
    "diff": DiffOperator,
    "mult": MultOperator,
    "div": DivOperator,
    "square": SquareOperator,
    "sqrt": SqrtOperator,
    "log": LogOperator,
    "exp": ExpOperator,
}


@declare_custom_block("HullSampleBlock", rule="build")
class HullSampleBlockData(BlockData):
    """Class for evaluating the expression tree for each sample"""

    @property
    def symbolic_regression_model(self):
        """Returns a pointer to the symbolic regression model"""
        return self.parent_block()

    def build(self, s):
        """rule for building the expression model for each sample"""
        pb = self.parent_block()
        input_data = pb.input_data_ref.loc[s]
        output_value = pb.output_data_ref.loc[s]

        @self.Block(pb.nodes_set)
        def node(blk, n):
            # Declare a variable to track the value at this node
            blk.val_node = Var(
                doc="Value at the node",
                bounds= (pb.var_bounds["lb"], pb.var_bounds["ub"]) if n == 1 else (min(0, pb.var_bounds["lb"]), max(0, pb.var_bounds["ub"])),
            ) # root node is always active

            # Defining an expression for the val_node variable arising from operands
            blk.value_from_operands = pyo.Expression(
                expr=sum(
                    pb.select_operator[n, op] * input_data[op]
                    for op in input_data.index
                )
                + pb.constant_val[n]
            )

            # Define a constraint to evaluate the value from all disjuncts
            if n in pb.terminal_nodes_set:
                # For terminal nodes, val_node = value from the operands chosen
                blk.evaluate_val_node_var = Constraint(
                    expr=blk.val_node == blk.value_from_operands
                )

        for n in pb.non_terminal_nodes_set:
            op_blocks = []
            for op in pb.operators_set:
                # Build operator blocks for all unary and binary operators
                setattr(
                    self.node[n],
                    op + "_operator",
                    OPERATOR_MODELS[op](bin_var=pb.select_operator[n, op]),
                )
                op_blocks.append(getattr(self.node[n], op + "_operator"))

            self.node[n].evaluate_val_node_var = Constraint(
                expr=self.node[n].val_node
                == sum(blk.val_node for blk in op_blocks)
                + self.node[n].value_from_operands
            )

            self.node[n].evaluate_val_left_node = Constraint(
                expr=self.node[2 * n].val_node
                == sum(blk.val_left_node for blk in op_blocks)
            )
            self.node[n].evaluate_val_right_node = Constraint(
                expr=self.node[2 * n + 1].val_node
                == sum(blk.val_right_node for blk in op_blocks)
            )

        self.residual = pyo.Var(doc="Residual value for the sample")
        self.calculate_residual = pyo.Constraint(
            expr=self.residual == output_value - self.node[1].val_node,
            doc="Computes the residual between prediction and the data",
        )
        self.square_of_residual = pyo.Expression(expr=self.residual**2)

    def add_symmetry_breaking_cuts(self, use_unit_bound: bool = False):
        """Adds symmetry breaking cuts to the sample"""
        srm = self.symbolic_regression_model
        vlb, vub = srm.var_bounds["lb"], srm.var_bounds["ub"]
        symmetric_operators = [
            op for op in ["sum", "mult"] if op in srm.binary_operators_set
        ]

        @self.Constraint(srm.non_terminal_nodes_set)
        def symmetry_breaking_constraints(blk, n):

            # RHS is either 1 or delta_n
            rhs = 1 if use_unit_bound else srm.select_node[n]

            return blk.node[2 * n].val_node - blk.node[2 * n + 1].val_node >= (
                vlb - vub
            ) * (
                2*rhs - (rhs - srm.select_operator[2*n, "cst"])
                - sum(srm.select_operator[n, op] for op in symmetric_operators)
            )

    def compare_node_values(self):
        """Compares the node values obtained from the model and manual calculation"""
        srm = self.symbolic_regression_model
        data = srm.input_data_ref.loc[self.index()]
        true_value = {
            n: srm.constant_val[n].value
            + sum(
                data[op] * srm.select_operator[n, op].value
                for op in srm.operands_set
                if op != "cst"
            )
            for n in srm.nodes_set
        }
        for n in range(len(srm.non_terminal_nodes_set), 0, -1):
            for op in srm.operators_set:
                if srm.select_operator[n, op].value > 0.99:
                    # Operator is selector
                    true_value[n] += getattr(
                        self.node[n], op + "_operator"
                    ).compute_node_value(true_value[2 * n], true_value[2 * n + 1])

        computed_value = {n: self.node[n].val_node.value for n in self.node}

        return pd.DataFrame.from_dict(
            {"True Value": true_value, "Computed Value": computed_value}
        )
