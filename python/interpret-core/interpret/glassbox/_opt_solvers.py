# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

"""Solver-agnostic optimization oracles for decision-focused learning.

The SPO+ objective needs an oracle for the downstream problem

    w*(c) in argmin_{w in S} c^T w      (or argmax for ``sense="max"``)

where only the linear cost vector ``c`` changes between calls and the feasible
region ``S`` is fixed. Every oracle in this module implements
:class:`OptimizationSolver`. To plug in another solver, subclass it and
implement :meth:`OptimizationSolver.solve`; override
:meth:`OptimizationSolver.solve_batch` to solve many cost vectors at once (for
example in parallel or with a vectorized closed form).
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

_SENSES = ("min", "max")


def _check_sense(sense: str) -> Literal["min", "max"]:
    if sense not in _SENSES:
        msg = f"sense must be 'min' or 'max', but got {sense!r}"
        raise ValueError(msg)
    return cast(Literal["min", "max"], sense)


class OptimizationSolver(ABC):
    """Oracle for ``argmin``/``argmax`` of a linear objective over a fixed feasible set.

    Subclasses implement :meth:`solve`. The feasible set may be anything the
    underlying solver can handle (LP, MILP, combinatorial), as long as the
    objective is linear in the cost vector, which is what SPO+ requires.

    Attributes:
        sense: ``"min"`` if the downstream problem minimizes ``c^T w``,
            ``"max"`` if it maximizes it.
    """

    sense: Literal["min", "max"] = "min"

    @abstractmethod
    def solve(self, cost: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return an optimal solution ``w`` for one cost vector.

        Args:
            cost: Cost vector of shape ``(n_vars,)``.

        Returns:
            Optimal decision of shape ``(n_vars,)``.
        """

    def solve_batch(self, costs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return optimal solutions for many cost vectors.

        The default implementation calls :meth:`solve` row by row. Override it
        to parallelize or vectorize.

        Args:
            costs: Cost matrix of shape ``(n_samples, n_vars)``.

        Returns:
            Solutions of shape ``(n_samples, n_vars)``.
        """
        costs = np.asarray(costs, dtype=np.float64)
        if costs.ndim != 2:
            msg = f"costs must be 2-dimensional, but got shape {costs.shape}"
            raise ValueError(msg)
        out = np.empty_like(costs)
        for i in range(costs.shape[0]):
            out[i] = self.solve(costs[i])
        return out


class CallableSolver(OptimizationSolver):
    """Wrap any Python function ``fn(cost) -> solution`` as an oracle.

    This is the quickest way to plug in another solver library (Pyomo, CVXPY,
    OR-Tools, a custom dynamic program, ...).

    Args:
        fn: Function mapping a cost vector of shape ``(n_vars,)`` to an
            optimal solution of shape ``(n_vars,)``.
        sense: ``"min"`` or ``"max"``, the sense that ``fn`` optimizes.
        batch_fn: Optional function mapping a cost matrix
            ``(n_samples, n_vars)`` to solutions ``(n_samples, n_vars)``.
    """

    def __init__(
        self,
        fn: Callable[[npt.NDArray[np.float64]], Any],
        sense: Literal["min", "max"] = "min",
        batch_fn: Callable[[npt.NDArray[np.float64]], Any] | None = None,
    ):
        self.fn = fn
        self.sense = _check_sense(sense)
        self.batch_fn = batch_fn

    def solve(self, cost):
        return np.asarray(self.fn(np.asarray(cost, dtype=np.float64)), np.float64)

    def solve_batch(self, costs):
        if self.batch_fn is None:
            return super().solve_batch(costs)
        return np.asarray(
            self.batch_fn(np.asarray(costs, dtype=np.float64)), np.float64
        )


class EnumerationSolver(OptimizationSolver):
    """Exact oracle over an explicitly enumerated feasible set.

    Useful for small combinatorial problems (e.g. all paths in a small graph)
    and for testing. Because the optimum of a linear objective over a polytope
    is attained at a vertex, enumerating the vertices is also exact for LPs.

    Args:
        solutions: Array of shape ``(n_solutions, n_vars)`` with one feasible
            solution per row.
        sense: ``"min"`` or ``"max"``.
    """

    def __init__(
        self,
        solutions: npt.ArrayLike,
        sense: Literal["min", "max"] = "min",
    ):
        self.solutions = solutions
        self.sense = _check_sense(sense)

    def _solutions(self):
        sols = np.asarray(self.solutions, dtype=np.float64)
        if sols.ndim != 2 or sols.shape[0] == 0:
            msg = "solutions must be a non-empty 2-dimensional array"
            raise ValueError(msg)
        return sols

    def solve(self, cost):
        return self.solve_batch(np.asarray(cost, np.float64).reshape(1, -1))[0]

    def solve_batch(self, costs):
        sols = self._solutions()
        values = np.asarray(costs, dtype=np.float64) @ sols.T
        best = values.argmax(axis=1) if self.sense == "max" else values.argmin(axis=1)
        return sols[best].copy()


class ScipySolver(OptimizationSolver):
    """Oracle backed by SciPy's HiGHS interface (``linprog`` / ``milp``).

    Solves ``min/max c^T w  s.t.  A_ub w <= b_ub,  A_eq w = b_eq,  bounds``.
    If ``integrality`` marks any variable as integer, ``scipy.optimize.milp``
    is used, otherwise ``scipy.optimize.linprog``.

    Args:
        A_ub, b_ub: Inequality constraints.
        A_eq, b_eq: Equality constraints.
        bounds: Variable bounds in ``linprog`` format, e.g. ``(0, None)`` or a
            list of ``(low, high)`` pairs.
        integrality: Optional array of length ``n_vars`` (0 = continuous,
            1 = integer), as in ``scipy.optimize.milp``.
        sense: ``"min"`` or ``"max"``.
        options: Extra options passed to the SciPy solver.
    """

    def __init__(
        self,
        A_ub: npt.ArrayLike | None = None,
        b_ub: npt.ArrayLike | None = None,
        A_eq: npt.ArrayLike | None = None,
        b_eq: npt.ArrayLike | None = None,
        bounds: Any = (0, None),
        integrality: npt.ArrayLike | None = None,
        sense: Literal["min", "max"] = "min",
        options: Mapping[str, Any] | None = None,
    ):
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.bounds = bounds
        self.integrality = integrality
        self.sense = _check_sense(sense)
        self.options = options

    def solve(self, cost):
        from scipy import optimize  # noqa: PLC0415 (optional dependency)

        cost = np.asarray(cost, dtype=np.float64)
        c = -cost if self.sense == "max" else cost

        integrality = None if self.integrality is None else np.asarray(self.integrality)
        if integrality is not None and np.any(integrality != 0):
            constraints = []
            if self.A_ub is not None:
                constraints.append(
                    optimize.LinearConstraint(self.A_ub, -np.inf, self.b_ub)
                )
            if self.A_eq is not None:
                constraints.append(
                    optimize.LinearConstraint(self.A_eq, self.b_eq, self.b_eq)
                )
            res = optimize.milp(
                c,
                constraints=constraints,
                integrality=integrality,
                bounds=self._milp_bounds(len(c)),
                options=dict(self.options or {}),
            )
        else:
            res = optimize.linprog(
                c,
                A_ub=self.A_ub,
                b_ub=self.b_ub,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                bounds=self.bounds,
                method="highs",
                options=dict(self.options or {}),
            )
        if res.x is None or not res.success:
            msg = f"SciPy solver failed: {res.message}"
            raise RuntimeError(msg)
        return np.asarray(res.x, dtype=np.float64)

    def _milp_bounds(self, n_vars):
        from scipy import optimize  # noqa: PLC0415 (optional dependency)

        bounds = self.bounds
        if bounds is None:
            return optimize.Bounds(np.zeros(n_vars), np.full(n_vars, np.inf))
        if (
            isinstance(bounds, tuple)
            and len(bounds) == 2
            and not isinstance(bounds[0], (tuple, list))
        ):
            bounds = [bounds] * n_vars
        lb = np.array([-np.inf if b[0] is None else b[0] for b in bounds], float)
        ub = np.array([np.inf if b[1] is None else b[1] for b in bounds], float)
        return optimize.Bounds(lb, ub)


class GurobiSolver(OptimizationSolver):
    """Oracle backed by a user-built ``gurobipy`` model.

    Build the feasible region once (variables and constraints) and pass the
    model together with the decision variables. For every cost vector the
    objective is replaced by ``cost @ x`` and the model is re-optimized, so
    Gurobi can warm-start from the previous solution.

    Example::

        import gurobipy as gp
        m = gp.Model()
        x = m.addMVar(n_edges, lb=0, ub=1)
        m.addConstr(A @ x == b)
        solver = GurobiSolver(m, x, sense="min")

    Args:
        model: A ``gurobipy.Model`` that contains the feasible region.
        x: The decision variables, as an ``MVar`` or a sequence of ``Var``.
            The order defines the order of the cost vector.
        sense: ``"min"`` or ``"max"``.
        params: Optional Gurobi parameters, e.g. ``{"Threads": 1}``.
            ``OutputFlag`` defaults to 0 unless given here.
        accept_suboptimal: If True, also accept solutions with status
            SUBOPTIMAL, TIME_LIMIT etc. as long as a feasible solution exists.
    """

    def __init__(
        self,
        model: Any,
        x: Any,
        sense: Literal["min", "max"] = "min",
        params: Mapping[str, Any] | None = None,
        accept_suboptimal: bool = False,
    ):
        self.model = model
        self.x = x
        self.sense = _check_sense(sense)
        self.params = params
        self.accept_suboptimal = accept_suboptimal
        self._configured = False

    def _configure(self):
        if self._configured:
            return
        params = dict(self.params or {})
        params.setdefault("OutputFlag", 0)
        for key, value in params.items():
            self.model.setParam(key, value)
        self.model.update()
        self._vars = self._var_list(self.x)
        self._configured = True

    @staticmethod
    def _var_list(x):
        tolist = getattr(x, "tolist", None)
        if tolist is not None:  # MVar
            return list(np.asarray(tolist(), dtype=object).ravel())
        return list(x)

    def solve(self, cost):
        import gurobipy as gp  # noqa: PLC0415 (optional dependency)
        from gurobipy import GRB  # noqa: PLC0415

        self._configure()
        cost = np.asarray(cost, dtype=np.float64)
        if cost.shape != (len(self._vars),):
            msg = f"cost has shape {cost.shape}, but the model has {len(self._vars)} decision variables"
            raise ValueError(msg)

        model = self.model
        model.setObjective(
            gp.LinExpr(cost.tolist(), self._vars),
            GRB.MAXIMIZE if self.sense == "max" else GRB.MINIMIZE,
        )
        model.optimize()

        status = model.Status
        if status != GRB.OPTIMAL and not (
            self.accept_suboptimal and model.SolCount > 0
        ):
            msg = f"Gurobi did not find an optimal solution (status {status})"
            raise RuntimeError(msg)
        return np.array(model.getAttr("X", self._vars), dtype=np.float64)

    def __deepcopy__(self, memo):
        # gurobipy models cannot be deep-copied directly. Copy the model and map
        # the decision variables by position, so that sklearn.base.clone works.
        self.model.update()
        new_model = self.model.copy()
        new_model.update()
        all_vars = new_model.getVars()
        new_x = [all_vars[v.index] for v in self._var_list(self.x)]
        return type(self)(
            new_model,
            new_x,
            sense=self.sense,
            params=copy.deepcopy(self.params, memo),
            accept_suboptimal=self.accept_suboptimal,
        )

    def __getstate__(self):
        msg = (
            "GurobiSolver cannot be pickled because gurobipy models are not "
            "picklable. Use n_jobs=1 / sequential training."
        )
        raise TypeError(msg)
