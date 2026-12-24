import pandas as pd
import pyomo.environ as pyo
import pytest

from pystar import SymbolicRegressionModel


def division_model(denominator_sign, denominators=(1.0,), **kwargs):
    data = pd.DataFrame({"x2": denominators, "y": 0.5})
    data["x1"] = 0.5 * data["x2"]
    return SymbolicRegressionModel(
        data=data, input_columns=["x1", "x2"], output_column="y", tree_depth=2,
        operators=["div"], model_type="hull", denominator_sign=denominator_sign, **kwargs
    )


@pytest.mark.parametrize("eps", [0, 1.01])
def test_invalid_division_eps(eps):
    with pytest.raises(ValueError, match="0 < eps <= 1"):
        division_model("nonzero", eps=eps)


@pytest.mark.parametrize("denominator_sign", ["nonzero", "consistent_among_samples"])
@pytest.mark.parametrize("bounds, eps, expected", [
    ((-0.01, 100), 1e-4, (-0.01, 100)),
    ((-1, 1), 1, (-1, 1)),
    ((1, 1), 1e-4, (1, 1)),
    ((-0.005, 1), 1e-4, (0.01, 1)),
    ((-1, 0.005), 1e-4, (-1, -0.01)),
    ((-0.005, 0.005), 1e-4, None),
])
def test_denominator_bounds(denominator_sign, bounds, eps, expected):
    m = division_model(denominator_sign, var_bounds=bounds, eps=eps)
    y = m.select_operator[1, "div"]
    if expected is None:
        assert y.fixed and y.value == 0
    else:
        assert not y.fixed
        assert m.samples[0].node[1].div_operator._tightened_interval == expected


@pytest.mark.parametrize("denominator_sign", ["nonzero", "positive", "consistent_among_samples"])
@pytest.mark.parametrize("denominators, feasible", [
    ((-1, 1), {"nonzero"}),
    ((-1, -2), {"nonzero", "consistent_among_samples"}),
    ((1, 2), {"nonzero", "positive", "consistent_among_samples"}),
    ((0, 1), set()),
    ((0.005, 1), set()),
])
def test_division_signs(denominator_sign, denominators, feasible):
    solver = pyo.SolverFactory("scip")
    if not solver.available(False):
        pytest.skip("SCIP is unavailable")

    m = division_model(denominator_sign, denominators)
    m.add_objective("sse")
    m.select_operator.fix(0)
    for node, op in [(1, "div"), (2, "x1"), (3, "x2")]:
        m.select_operator[node, op].fix(1)

    result = solver.solve(m, load_solutions=False)
    if denominator_sign in feasible:
        assert result.solver.termination_condition == pyo.TerminationCondition.optimal
        m.solutions.load_from(result)
        assert pyo.value(m.sum_square_residual) < 1e-8
    else:
        assert result.solver.termination_condition == pyo.TerminationCondition.infeasible
