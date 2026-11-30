# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

"""SPO+ ("Smart Predict-then-Optimize") training for EBMs.

Predict-then-optimize setting: an EBM predicts a cost vector ``c_hat(x)`` that
is fed into a downstream linear problem ``min_{w in S} c^T w``. Instead of
fitting ``c_hat`` by squared error, SPO+ (Elmachtoub & Grigas, "Smart
'Predict, then Optimize'", Management Science 2022) trains on the convex
surrogate of the decision regret

    l_SPO+(c_hat, c) = max_{w in S} (c - 2 c_hat)^T w + 2 c_hat^T w*(c) - z*(c)

with subgradient ``2 (w*(c) - w*(2 c_hat - c))`` with respect to ``c_hat``.
The gradient needs one solver call per sample. The solver is pluggable through
:class:`interpret.glassbox.OptimizationSolver` (Gurobi, SciPy/HiGHS, an
enumerated feasible set, or any Python callable).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ._custom_objective_ebm import CustomObjectiveEBM
from ._ebm_core._python_objective import PythonObjective
from ._opt_solvers import OptimizationSolver


class SPOTarget:
    """True costs with their optimal solutions and objective values.

    Row-indexable container used as the target of :class:`SPOPlusObjective`.

    Attributes:
        costs: (n_samples, n_vars) true cost vectors ``c``.
        solutions: (n_samples, n_vars) optimal decisions ``w*(c)``.
        objectives: (n_samples,) optimal values ``z*(c) = c^T w*(c)``.
    """

    __slots__ = ("costs", "objectives", "solutions")

    def __init__(self, costs, solutions, objectives):
        self.costs = costs
        self.solutions = solutions
        self.objectives = objectives

    def __len__(self):
        return len(self.costs)

    def __getitem__(self, idx):
        return SPOTarget(self.costs[idx], self.solutions[idx], self.objectives[idx])

    @property
    def shape(self):
        return self.costs.shape


def _sign(solver):
    sense = getattr(solver, "sense", "min")
    if sense not in ("min", "max"):
        msg = f"solver.sense must be 'min' or 'max', got {sense!r}"
        raise ValueError(msg)
    return 1.0 if sense == "min" else -1.0


def _weights(sample_weight):
    return None if sample_weight is None else np.asarray(sample_weight, np.float64)


def _solve_batch(solver, costs):
    costs = np.ascontiguousarray(costs, dtype=np.float64)
    sols = np.asarray(solver.solve_batch(costs), dtype=np.float64)
    if sols.shape != costs.shape:
        msg = f"solver.solve_batch returned shape {sols.shape}, expected {costs.shape}"
        raise ValueError(msg)
    return sols


def make_spo_target(
    costs: npt.ArrayLike,
    solver: OptimizationSolver,
    solutions: npt.ArrayLike | None = None,
) -> SPOTarget:
    """Solve the true problems once and pack costs, solutions and objective values."""
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim == 1:
        costs = costs.reshape(-1, 1)
    if costs.ndim != 2:
        msg = (
            f"costs must be 2-dimensional (n_samples, n_vars), got shape {costs.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(costs)):
        msg = "costs contain non-finite values"
        raise ValueError(msg)
    sols: npt.NDArray[np.float64]
    if solutions is None:
        sols = _solve_batch(solver, costs)
    else:
        sols = np.asarray(solutions, dtype=np.float64)
        if sols.shape != costs.shape:
            msg = f"solutions has shape {sols.shape}, expected {costs.shape}"
            raise ValueError(msg)
    objectives = np.einsum("ij,ij->i", costs, sols)
    return SPOTarget(costs, sols, objectives)


def spo_plus_loss(
    pred_costs: npt.ArrayLike,
    target: SPOTarget,
    solver: OptimizationSolver,
    sample_weight: npt.ArrayLike | None = None,
    reduce: bool = True,
):
    """SPO+ loss of predicted costs. Returns the weighted mean, or per-sample values."""
    pred = np.asarray(pred_costs, dtype=np.float64)
    q = 2.0 * pred - target.costs
    w_q = _solve_batch(solver, q)
    per_sample = _sign(solver) * (
        -np.einsum("ij,ij->i", q, w_q)
        + 2.0 * np.einsum("ij,ij->i", pred, target.solutions)
        - target.objectives
    )
    if not reduce:
        return per_sample
    return float(np.average(per_sample, weights=_weights(sample_weight)))


def decision_regret(
    pred_costs: npt.ArrayLike,
    target: SPOTarget,
    solver: OptimizationSolver,
    sample_weight: npt.ArrayLike | None = None,
    normalized: bool = True,
    reduce: bool = True,
):
    """Regret of acting on predicted costs: ``c^T w*(c_hat) - z*(c)`` (sign-adjusted for max).

    With ``normalized=True`` the summed regret is divided by ``sum |z*(c)|``,
    the "normalized regret" used in the SPO literature.
    """
    pred = np.asarray(pred_costs, dtype=np.float64)
    w_pred = _solve_batch(solver, pred)
    per_sample = _sign(solver) * (
        np.einsum("ij,ij->i", target.costs, w_pred) - target.objectives
    )
    if not reduce:
        return per_sample
    if normalized:
        w = np.ones(len(per_sample)) if sample_weight is None else sample_weight
        w = np.asarray(w, dtype=np.float64)
        denom = float(np.sum(w * np.abs(target.objectives)))
        if denom == 0.0:
            return float(np.sum(w * per_sample))
        return float(np.sum(w * per_sample) / denom)
    return float(np.average(per_sample, weights=_weights(sample_weight)))


class SPOPlusObjective(PythonObjective):
    """SPO+ loss as a :class:`PythonObjective`.

    Args:
        solver: Oracle for the downstream problem.
        metric: Validation metric for early stopping: "spo+" (the surrogate
            loss) or "regret" (normalized decision regret).
    """

    def __init__(
        self,
        solver: OptimizationSolver,
        metric: Literal["spo+", "regret"] = "spo+",
    ):
        self.solver = solver
        self.metric_name = metric

    def prepare_target(self, y, solutions=None):
        if isinstance(y, SPOTarget):
            return y
        return make_spo_target(y, self.solver, solutions)

    def n_outputs(self, target):
        return int(target.costs.shape[1])

    def init_score(self, target, sample_weight):
        # least-squares intercept: a natural, scale-correct starting point
        return np.average(target.costs, axis=0, weights=sample_weight)

    def gradient(self, target, scores):
        w_q = _solve_batch(self.solver, 2.0 * scores - target.costs)
        return 2.0 * _sign(self.solver) * (target.solutions - w_q)

    def loss(self, target, scores, sample_weight=None):
        return spo_plus_loss(scores, target, self.solver, sample_weight)

    def metric(self, target, scores, sample_weight=None):
        if self.metric_name == "spo+":
            return self.loss(target, scores, sample_weight)
        if self.metric_name == "regret":
            return decision_regret(scores, target, self.solver, sample_weight)
        msg = f"metric must be 'spo+' or 'regret', got {self.metric_name!r}"
        raise ValueError(msg)


class SPOPlusEBM(CustomObjectiveEBM):
    """Explainable Boosting Machine for predict-then-optimize, trained with SPO+.

    Predicts a cost vector ``c_hat(x)`` (one additive EBM per cost coordinate)
    and trains it on the SPO+ loss of the downstream linear problem defined by
    ``solver``. The gradient is computed in Python by calling the solver, so
    any solver can be used and no change to libebm is needed.

    Each gradient evaluation solves one problem per (sub)sampled training row.
    Use ``subsample`` to trade accuracy for speed. Early stopping solves one
    problem per validation row each round.

    Args:
        solver: An :class:`OptimizationSolver`, e.g. ``GurobiSolver``,
            ``ScipySolver``, ``EnumerationSolver`` or ``CallableSolver``.
        early_stopping_metric: "spo+" or "regret" on the validation set.
        cost_scale: "auto" divides the costs by their mean absolute value
            during training and scales the model back afterwards. SPO+ is
            positively homogeneous, so this does not change the optimum, but
            it makes ``learning_rate`` independent of the cost units. A float
            uses that scale and None disables scaling. The ``metric`` passed
            to ``callback`` is in scaled units.

        All other arguments are as for :class:`CustomObjectiveEBM`.

    Attributes:
        cost_scale_: The scale that was used during training.
    """

    def __init__(
        self,
        solver: OptimizationSolver | None = None,
        *,
        early_stopping_metric: Literal["spo+", "regret"] = "spo+",
        cost_scale: float | Literal["auto"] | None = "auto",
        feature_names: Sequence[str | None] | None = None,
        feature_types: Sequence[Any] | None = None,
        max_bins: int = 256,
        max_interaction_bins: int = 32,
        interactions: Any = 0,
        exclude: Any = None,
        validation_size: float = 0.15,
        outer_bags: int = 1,
        inner_bags: int = 0,
        learning_rate: float = 0.05,
        smoothing_rounds: int = 25,
        interaction_smoothing_rounds: int = 10,
        max_rounds: int = 1000,
        early_stopping_rounds: int = 50,
        early_stopping_tolerance: float = 1e-5,
        subsample: float = 1.0,
        gradient_refresh: Literal["round", "term"] = "round",
        min_samples_leaf: int = 4,
        min_hessian: float = 0.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        max_delta_step: float = 0.0,
        min_cat_samples: int = 10,
        cat_smooth: float = 10.0,
        missing: Literal["low", "high", "separate", "gain"] = "separate",
        max_leaves: int = 2,
        monotone_constraints: Sequence[int] | None = None,
        callback: Callable[..., Any] | None = None,
        random_state: int | None = 42,
    ):
        super().__init__(
            objective=None,
            feature_names=feature_names,
            feature_types=feature_types,
            max_bins=max_bins,
            max_interaction_bins=max_interaction_bins,
            interactions=interactions,
            exclude=exclude,
            validation_size=validation_size,
            outer_bags=outer_bags,
            inner_bags=inner_bags,
            learning_rate=learning_rate,
            smoothing_rounds=smoothing_rounds,
            interaction_smoothing_rounds=interaction_smoothing_rounds,
            max_rounds=max_rounds,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_tolerance=early_stopping_tolerance,
            subsample=subsample,
            gradient_refresh=gradient_refresh,
            min_samples_leaf=min_samples_leaf,
            min_hessian=min_hessian,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            max_delta_step=max_delta_step,
            min_cat_samples=min_cat_samples,
            cat_smooth=cat_smooth,
            missing=missing,
            max_leaves=max_leaves,
            monotone_constraints=monotone_constraints,
            callback=callback,
            random_state=random_state,
        )
        # objective is derived from solver, so it is not a constructor argument
        del self.objective
        self.solver = solver
        self.early_stopping_metric = early_stopping_metric
        self.cost_scale = cost_scale

    def _require_solver(self) -> OptimizationSolver:
        if self.solver is None:
            msg = "SPOPlusEBM requires a solver"
            raise ValueError(msg)
        return self.solver

    def _get_objective(self) -> SPOPlusObjective:
        return SPOPlusObjective(
            self._require_solver(), metric=self.early_stopping_metric
        )

    def _target(self, y, solutions=None):
        return self._get_objective().prepare_target(y, solutions)

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        init_score: Any = None,
        solutions: Any = None,
    ) -> SPOPlusEBM:
        """Fit on true cost vectors.

        Args:
            X: Features of shape (n_samples, n_features).
            y: True costs of shape (n_samples, n_vars).
            sample_weight: Optional per-sample weights.
            init_score: Optional starting cost predictions (n_samples, n_vars)
                or a fitted model whose ``predict(X)`` returns them, for
                example an MSE model to warm-start from. Pass the same to
                :meth:`predict`.
            solutions: Optional precomputed optimal decisions ``w*(y)``.
                Computed with the solver if omitted.

        Returns:
            Itself.
        """
        objective = self._get_objective()
        target = objective.prepare_target(y, solutions)

        scale = self.cost_scale
        if scale is None:
            scale = 1.0
        elif isinstance(scale, str):
            if scale != "auto":
                msg = "cost_scale must be 'auto', a positive float or None"
                raise ValueError(msg)
            w = None if sample_weight is None else np.asarray(sample_weight, float)
            per_row = np.mean(np.abs(target.costs), axis=1)
            scale = float(np.average(per_row, weights=w))
            if not np.isfinite(scale) or scale <= 0.0:
                scale = 1.0
        else:
            scale = float(scale)
            if not scale > 0.0:
                msg = "cost_scale must be positive"
                raise ValueError(msg)

        scaled = SPOTarget(
            target.costs / scale, target.solutions, target.objectives / scale
        )
        if init_score is not None:
            if hasattr(init_score, "predict"):
                init_score = init_score.predict(X)
            init_score = np.asarray(init_score, dtype=np.float64) / scale

        self._fit_target(X, scaled, objective, sample_weight, init_score)

        self.intercept_ = self.intercept_ * scale
        self.bagged_intercept_ = self.bagged_intercept_ * scale
        self.term_scores_ = [s * scale for s in self.term_scores_]
        self.bagged_scores_ = [s * scale for s in self.bagged_scores_]
        self.standard_deviations_ = [s * scale for s in self.standard_deviations_]
        self.min_score_ = self.min_score_ * scale
        self.max_score_ = self.max_score_ * scale
        self.cost_scale_ = scale
        return self

    def decide(self, X: Any, init_score: Any = None) -> npt.NDArray[np.float64]:
        """Optimal decisions ``w*(c_hat(x))`` for the predicted costs."""
        return _solve_batch(self._require_solver(), self.predict(X, init_score))

    def regret(
        self,
        X: Any,
        y: Any,
        solutions: Any = None,
        sample_weight: Any = None,
        normalized: bool = True,
        init_score: Any = None,
    ) -> float:
        """Decision regret on (X, true costs y). Normalized by ``sum |z*|`` by default."""
        return decision_regret(
            self.predict(X, init_score),
            self._target(y, solutions),
            self._require_solver(),
            sample_weight,
            normalized=normalized,
        )

    def spo_plus_loss(
        self,
        X: Any,
        y: Any,
        solutions: Any = None,
        sample_weight: Any = None,
        init_score: Any = None,
    ) -> float:
        """Mean SPO+ loss on (X, true costs y), in the units of y."""
        return spo_plus_loss(
            self.predict(X, init_score),
            self._target(y, solutions),
            self._require_solver(),
            sample_weight,
        )

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Negative normalized regret (higher is better), for sklearn model selection."""
        return -self.regret(X, y, sample_weight=sample_weight)
