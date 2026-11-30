# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import copy
import itertools

import numpy as np
import pytest
from interpret import develop
from interpret.glassbox import (
    CallableSolver,
    CallbackAction,
    CustomObjectiveEBM,
    EnumerationSolver,
    ExplainableBoostingRegressor,
    MSEObjective,
    ScipySolver,
    SPOPlusEBM,
    SPOPlusObjective,
    decision_regret,
    make_spo_target,
    spo_plus_loss,
)


def _grid_shortest_path(k):
    """Monotone paths and flow constraints of a k x k grid (edges right/down)."""
    nodes = [(i, j) for i in range(k) for j in range(k)]
    edges = [((i, j), (i, j + 1)) for i in range(k) for j in range(k - 1)]
    edges += [((i, j), (i + 1, j)) for i in range(k - 1) for j in range(k)]
    paths = []
    for moves in set(itertools.permutations("R" * (k - 1) + "D" * (k - 1))):
        pos = (0, 0)
        w = np.zeros(len(edges))
        for m in moves:
            nxt = (pos[0], pos[1] + 1) if m == "R" else (pos[0] + 1, pos[1])
            w[edges.index((pos, nxt))] = 1.0
            pos = nxt
        paths.append(w)
    A = np.zeros((len(nodes), len(edges)))
    for e, (u, v) in enumerate(edges):
        A[nodes.index(u), e] = 1.0
        A[nodes.index(v), e] = -1.0
    b = np.zeros(len(nodes))
    b[0], b[-1] = 1.0, -1.0
    return np.array(sorted(paths, key=tuple)), A, b


PATHS, A_EQ, B_EQ = _grid_shortest_path(3)
N_EDGES = PATHS.shape[1]


def _data(n=300, seed=0):
    rs = np.random.RandomState(seed)
    p = 4
    B = rs.binomial(1, 0.5, (N_EDGES, p))
    X = rs.randn(n, p)
    C = ((X @ B.T) / np.sqrt(p) + 3) ** 2 / 9 + 1
    C *= rs.uniform(0.8, 1.2, C.shape)
    return X, C


def _small(**kwargs):
    params = {
        "max_rounds": 40,
        "smoothing_rounds": 0,
        "early_stopping_rounds": 0,
        "validation_size": 0,
        "max_bins": 32,
        "random_state": 1,
    }
    params.update(kwargs)
    return params


def test_solvers_agree():
    rs = np.random.RandomState(1)
    costs = rs.rand(20, N_EDGES)
    enum = EnumerationSolver(PATHS)
    scipy_solver = ScipySolver(A_eq=A_EQ, b_eq=B_EQ, bounds=(0, 1))
    milp = ScipySolver(
        A_eq=A_EQ, b_eq=B_EQ, bounds=(0, 1), integrality=np.ones(N_EDGES)
    )
    expected = enum.solve_batch(costs)
    assert np.allclose(scipy_solver.solve_batch(costs), expected)
    assert np.allclose(milp.solve_batch(costs), expected)
    call = CallableSolver(lambda c: PATHS[np.argmin(PATHS @ c)])
    assert np.allclose(call.solve_batch(costs), expected)


def test_gurobi_solver_agrees():
    gp = pytest.importorskip("gurobipy")
    from interpret.glassbox import GurobiSolver  # noqa: PLC0415

    try:
        model = gp.Model()
    except gp.GurobiError:  # pragma: no cover
        pytest.skip("no Gurobi license")
    x = model.addMVar(N_EDGES, lb=0, ub=1)
    model.addConstr(A_EQ @ x == B_EQ)
    solver = GurobiSolver(model, x)
    costs = np.random.RandomState(2).rand(10, N_EDGES)
    assert np.allclose(
        solver.solve_batch(costs), EnumerationSolver(PATHS).solve_batch(costs)
    )

    # deepcopy (used by sklearn.clone) creates an independent model
    solver2 = copy.deepcopy(solver)
    assert solver2.model is not solver.model
    assert np.allclose(solver2.solve_batch(costs), solver.solve_batch(costs))


def test_spo_plus_loss_properties():
    enum = EnumerationSolver(PATHS)
    _, C = _data(50)
    target = make_spo_target(C, enum)
    # SPO+ is zero at the true costs and non-negative elsewhere
    assert spo_plus_loss(C, target, enum, reduce=False) == pytest.approx(
        np.zeros(len(C)), abs=1e-12
    )
    pred = C + np.random.RandomState(3).randn(*C.shape)
    loss = spo_plus_loss(pred, target, enum, reduce=False)
    assert np.all(loss >= -1e-12)
    # SPO+ upper-bounds the regret
    regret = decision_regret(pred, target, enum, reduce=False)
    assert np.all(loss + 1e-12 >= regret)


def test_spo_plus_gradient_matches_finite_differences():
    enum = EnumerationSolver(PATHS)
    objective = SPOPlusObjective(enum)
    _, C = _data(30)
    target = objective.prepare_target(C)
    rs = np.random.RandomState(4)
    pred = C + rs.randn(*C.shape)
    grad = objective.gradient(target, pred)
    direction = rs.randn(*C.shape)
    eps = 1e-7
    plus = spo_plus_loss(pred + eps * direction, target, enum, reduce=False)
    minus = spo_plus_loss(pred - eps * direction, target, enum, reduce=False)
    numeric = (plus - minus) / (2 * eps)
    assert np.allclose(numeric, np.sum(grad * direction, axis=1), atol=1e-5)


def test_max_sense_equals_negated_min():
    _, C = _data(40)
    pred = C + np.random.RandomState(5).randn(*C.shape)
    obj_min = SPOPlusObjective(EnumerationSolver(PATHS, sense="min"))
    obj_max = SPOPlusObjective(EnumerationSolver(PATHS, sense="max"))
    t_min = obj_min.prepare_target(C)
    t_max = obj_max.prepare_target(-C)
    assert np.allclose(obj_max.gradient(t_max, -pred), -obj_min.gradient(t_min, pred))
    assert obj_max.loss(t_max, -pred) == pytest.approx(obj_min.loss(t_min, pred))


@pytest.fixture
def fixed_feature_order():
    old = develop.get_option("randomize_initial_feature_order")
    develop.set_option("randomize_initial_feature_order", False)
    yield
    develop.set_option("randomize_initial_feature_order", old)


@pytest.mark.usefixtures("fixed_feature_order")
def test_mse_hook_matches_native_ebm():
    # The Python hook boosts the native rmse objective on the Python gradient.
    # For MSE that gradient is the native one, so both must agree exactly.
    rs = np.random.RandomState(0)
    X = rs.randn(400, 3)
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 + 0.1 * rs.randn(400)
    common = {
        "max_bins": 32,
        "learning_rate": 0.05,
        "max_rounds": 60,
        "validation_size": 0,
        "early_stopping_rounds": 0,
        "smoothing_rounds": 0,
        "interactions": 0,
        "outer_bags": 1,
        "random_state": 3,
    }
    native = ExplainableBoostingRegressor(
        greedy_ratio=0, cyclic_progress=1.0, **common
    ).fit(X, y)
    for refresh in ("term", "round"):
        hook = CustomObjectiveEBM(
            MSEObjective(), gradient_refresh=refresh, **common
        ).fit(X, y)
        assert np.allclose(hook.predict(X).ravel(), native.predict(X), atol=1e-10)


def test_spoplus_ebm_reduces_training_loss():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    start = SPOPlusEBM(enum, **_small(max_rounds=0)).fit(X, C)
    fitted = SPOPlusEBM(enum, **_small()).fit(X, C)
    assert fitted.spo_plus_loss(X, C) < 0.8 * start.spo_plus_loss(X, C)
    assert fitted.predict(X).shape == C.shape
    decisions = fitted.decide(X[:5])
    assert decisions.shape == (5, N_EDGES)
    assert all(any(np.array_equal(d, p) for p in PATHS) for d in decisions)
    assert 0.0 <= fitted.regret(X, C) < start.regret(X, C)


def test_spoplus_cost_scale_invariance():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    m1 = SPOPlusEBM(enum, **_small()).fit(X, C)
    m10 = SPOPlusEBM(enum, **_small()).fit(X, 10.0 * C)
    assert m10.cost_scale_ == pytest.approx(10.0 * m1.cost_scale_)
    assert np.allclose(m10.predict(X), 10.0 * m1.predict(X))


def test_spoplus_to_ebm_and_explanations():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    model = SPOPlusEBM(enum, interactions=[(0, 1)], outer_bags=2, **_small()).fit(X, C)
    assert (0, 1) in model.term_features_
    pred = model.predict(X)
    for k in (0, N_EDGES - 1):
        ebm = model.to_ebm(k)
        assert np.allclose(ebm.predict(X), pred[:, k])
    assert np.allclose(model.eval_terms(X).sum(axis=1) + model.intercept_, pred)
    assert model.explain_global(output=2) is not None
    assert model.explain_local(X[:3], C[:3, 2], output=2) is not None
    assert model.term_importances().shape == (len(model.term_features_), N_EDGES)


def test_spoplus_fast_interactions_and_options():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    weights = np.random.RandomState(6).uniform(0.5, 2.0, len(X))
    model = SPOPlusEBM(
        enum,
        interactions=2,
        subsample=0.5,
        gradient_refresh="term",
        early_stopping_metric="regret",
        **_small(validation_size=0.2, early_stopping_rounds=5, max_rounds=20),
    ).fit(X, C, sample_weight=weights)
    assert sum(len(t) == 2 for t in model.term_features_) == 2
    assert np.all(np.isfinite(model.predict(X)))


def test_spoplus_warm_start_and_precomputed_solutions():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    mse = CustomObjectiveEBM(MSEObjective(), **_small()).fit(X, C)
    solutions = enum.solve_batch(C)
    model = SPOPlusEBM(enum, **_small(max_rounds=10)).fit(
        X, C, init_score=mse, solutions=solutions
    )
    loss_mse = spo_plus_loss(mse.predict(X), make_spo_target(C, enum), enum)
    assert model.spo_plus_loss(X, C, init_score=mse) <= loss_mse + 1e-9


def test_callback_stop():
    enum = EnumerationSolver(PATHS)
    X, C = _data()
    steps = []

    def cb(*, bag, stage, step, metric):  # noqa: ARG001
        steps.append(step)
        return CallbackAction.STOP_ALL if step == 3 else None

    SPOPlusEBM(enum, callback=cb, **_small()).fit(X, C)
    assert steps == [1, 2, 3]


def test_sklearn_clone_and_params():
    sklearn_base = pytest.importorskip("sklearn.base")
    enum = EnumerationSolver(PATHS)
    model = SPOPlusEBM(enum, learning_rate=0.1)
    params = model.get_params()
    assert params["learning_rate"] == 0.1
    assert "objective" not in params
    cloned = sklearn_base.clone(model)
    assert cloned.learning_rate == 0.1
    X, C = _data(100)
    assert cloned.fit(X, C).score(X, C) <= 0.0


def test_invalid_gradient_shape_raises():
    class Bad(MSEObjective):
        def gradient(self, target, scores):  # noqa: ARG002
            return np.zeros((len(scores), 7))

    X, C = _data(50)
    with pytest.raises(ValueError, match="gradient returned shape"):
        CustomObjectiveEBM(Bad(), **_small()).fit(X, C)
