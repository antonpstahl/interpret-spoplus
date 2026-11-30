# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

"""Boosting EBMs on objectives that are defined in Python.

libebm only knows the objectives that are compiled into it. To boost on a loss
whose gradient is computed in Python (for example SPO+, whose gradient needs a
call to an optimization solver) this module uses an identity of the native
``rmse`` objective instead of changing the C++ code:

    With target ``y = 0`` and initial scores ``s``, the per-sample gradient that
    libebm boosts on is ``s - y = s``.

Passing the Python gradient ``g`` as ``init_scores`` of an ``rmse`` booster on
a dataset whose target is all zeros therefore makes libebm grow its shallow
trees on ``g`` and return the update ``-learning_rate * sum(w * g) / sum(w)``
per leaf. Binning, split finding, ``min_samples_leaf``, regularization,
monotonicity, missing-value handling and smoothing all stay native.

Objectives with ``d`` outputs (for example a cost vector per sample) use one
booster per output, and each term tensor gets a trailing dimension of size
``d``, as in multiclass EBMs.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import ExitStack
from typing import Any

import numpy as np
import numpy.typing as npt

from ... import develop
from ...utils._native import Booster, InteractionDetector, Native
from ._callbacks import CallbackAction, _coerce_callback_action

_log = logging.getLogger(__name__)


class PythonObjective(ABC):
    """Base class for EBM objectives whose gradient is computed in Python.

    The target is whatever :meth:`prepare_target` returns. The training loop
    only needs ``len(target)`` and ``target[idx]`` for an integer index array,
    so a NumPy array or a small container class with ``__getitem__`` works.
    Scores always have shape ``(n_samples, n_outputs)``.

    Only first-order information is used: libebm takes a gradient step of size
    ``learning_rate`` on the leaf-wise weighted mean gradient.
    """

    def prepare_target(self, y: Any) -> Any:
        """Convert the ``y`` passed to ``fit`` into the target container."""
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2:
            msg = f"y must be 1 or 2 dimensional, but has shape {y.shape}"
            raise ValueError(msg)
        return y

    def n_outputs(self, target: Any) -> int:
        """Number of scores per sample."""
        return int(target.shape[1])

    def init_score(
        self,
        target: Any,
        sample_weight: npt.NDArray[np.float64] | None,  # noqa: ARG002
    ) -> npt.NDArray[np.float64]:
        """Constant starting score of shape ``(n_outputs,)``. Defaults to zeros."""
        return np.zeros(self.n_outputs(target), np.float64)

    @abstractmethod
    def gradient(
        self, target: Any, scores: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Per-sample (sub)gradient of the loss w.r.t. the scores, shape ``(n, n_outputs)``."""

    @abstractmethod
    def loss(
        self,
        target: Any,
        scores: npt.NDArray[np.float64],
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Weighted mean loss. Lower is better."""

    def metric(
        self,
        target: Any,
        scores: npt.NDArray[np.float64],
        sample_weight: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Validation metric used for early stopping. Lower is better."""
        return self.loss(target, scores, sample_weight)


class MSEObjective(PythonObjective):
    """Mean squared error in Python, for multi-output regression and as a reference.

    ``loss = mean_i mean_k (s_ik - y_ik)^2``. The gradient used for boosting is
    ``s - y``, which equals the native ``rmse`` gradient.
    """

    def init_score(self, target, sample_weight):
        return np.average(target, axis=0, weights=sample_weight)

    def gradient(self, target, scores):
        return scores - target

    def loss(self, target, scores, sample_weight=None):
        per_sample = np.mean((scores - target) ** 2, axis=1)
        return float(np.average(per_sample, weights=sample_weight))


def _check_gradient(grad, n_samples, n_outputs):
    grad = np.asarray(grad, dtype=np.float64)
    if grad.ndim == 1 and n_outputs == 1:
        grad = grad.reshape(-1, 1)
    if grad.shape != (n_samples, n_outputs):
        msg = f"objective.gradient returned shape {grad.shape}, expected {(n_samples, n_outputs)}"
        raise ValueError(msg)
    if not np.all(np.isfinite(grad)):
        msg = "objective.gradient returned non-finite values"
        raise ValueError(msg)
    return grad


def _make_bag(n_all, idx):
    """int8 bag selecting ``idx`` (sorted) from ``n_all`` samples, or None for all."""
    if len(idx) == n_all:
        return None
    bag = np.zeros(n_all, np.int8)
    bag[idx] = 1
    return bag


def _term_scores(model, term_bin_indexes, n_samples, n_outputs):
    scores = np.zeros((n_samples, n_outputs), np.float64)
    for tensor, bin_indexes in zip(model, term_bin_indexes, strict=True):
        scores += tensor[bin_indexes]
    return scores


def boost_python_objective(
    *,
    objective: PythonObjective,
    target: Any,
    sample_weight: npt.NDArray[np.float64] | None,
    base_scores: npt.NDArray[np.float64],
    dataset: Any,
    term_features: list[tuple[int, ...]],
    term_bin_indexes: list[Any],
    nominals: Any,
    train_idx: npt.NDArray[np.int64],
    val_idx: npt.NDArray[np.int64],
    rng: Any,
    np_rng: np.random.Generator,
    bag_idx: int,
    stage: int,
    max_rounds: int,
    learning_rate: float,
    smoothing_rounds: int,
    nominal_smoothing: bool,
    early_stopping_rounds: int,
    early_stopping_tolerance: float,
    subsample: float,
    gradient_refresh: str,
    n_inner_bags: int,
    min_samples_leaf: int,
    min_hessian: float,
    reg_alpha: float,
    reg_lambda: float,
    max_delta_step: float,
    min_cat_samples: int,
    cat_smooth: float,
    missing: str,
    max_leaves: int,
    monotone_constraints: list[npt.NDArray[np.int32] | None] | None,
    callback: Any,
):
    """Cyclic boosting of ``term_features`` on a Python objective.

    Each round computes the objective's gradient on (a subsample of) the
    training rows and grows one tree per term and output on it. With
    ``gradient_refresh="round"`` the gradient is computed once per round and the
    terms are fitted one after another to the remaining part of that gradient
    (cyclic coordinate descent on the linearized loss). With
    ``gradient_refresh="term"`` the gradient is recomputed before every term,
    which is the classic EBM schedule but needs one gradient evaluation per term.

    Returns:
        (model, best_round, stop_all) where model is a list of tensors of shape
        ``(*term_bins, n_outputs)``.
    """
    n_all = len(target)
    n_outputs = base_scores.shape[1]
    n_terms = len(term_features)
    native = Native.get_native_singleton()

    model: list[npt.NDArray[np.float64]] | None = None
    if n_terms == 0 or max_rounds <= 0:
        return [], 0, False

    if gradient_refresh not in ("round", "term"):
        msg = f"gradient_refresh must be 'round' or 'term', got {gradient_refresh!r}"
        raise ValueError(msg)

    missing_flag = {
        "low": Native.TermBoostFlags_MissingLow,
        "high": Native.TermBoostFlags_MissingHigh,
        "separate": Native.TermBoostFlags_MissingSeparate,
        "gain": 0,
    }.get(missing)
    if missing_flag is None:
        msg = f"Unrecognized missing option '{missing}'. Expected 'low', 'high', 'separate', or 'gain'."
        raise ValueError(msg)

    # per-term settings, mirroring _boost.boost
    term_has_nominal = [any(nominals[i] for i in fs) for fs in term_features]
    term_reg_lambda = []
    term_min_samples_leaf = []
    term_learning_rate = []
    for fs, has_nominal in zip(term_features, term_has_nominal, strict=True):
        lam = reg_lambda
        msl = min_samples_leaf
        lr = learning_rate
        if has_nominal:
            lam += develop.get_option("cat_l2")
            if develop.get_option("min_samples_leaf_nominal") is not None:
                msl = develop.get_option("min_samples_leaf_nominal")
            if len(fs) == 1:
                lr *= develop.get_option("learning_rate_scale")
        term_reg_lambda.append(lam)
        term_min_samples_leaf.append(msl)
        term_learning_rate.append(lr)

    scores = base_scores.copy()
    val_target = target[val_idx] if len(val_idx) else None
    val_weight = None if sample_weight is None else sample_weight[val_idx]
    use_early_stopping = early_stopping_rounds > 0 and len(val_idx) > 0

    n_sub = len(train_idx)
    if subsample < 1.0:
        n_sub = max(1, int(np.ceil(subsample * len(train_idx))))

    best_metric = np.inf
    best_model = None
    best_round = 0
    rounds_since_best = 0
    stop_all = False
    round_idx = 0

    for round_idx in range(max_rounds):
        is_smoothing = round_idx < smoothing_rounds

        if n_sub < len(train_idx):
            sub_idx = np.sort(np_rng.choice(train_idx, size=n_sub, replace=False))
        else:
            sub_idx = train_idx
        bag = _make_bag(n_all, sub_idx)
        sub_target = target[sub_idx]

        order = np.arange(n_terms)
        if develop.get_option("randomize_feature_order") or (
            round_idx == 0 and develop.get_option("randomize_initial_feature_order")
        ):
            native.shuffle(rng, order)

        chunks = [order] if gradient_refresh == "round" else [[t] for t in order]
        for chunk in chunks:
            grad = _check_gradient(
                objective.gradient(sub_target, scores[sub_idx]),
                len(sub_idx),
                n_outputs,
            )
            with ExitStack() as stack:
                boosters = [
                    stack.enter_context(
                        Booster(
                            dataset,
                            None,
                            bag,
                            np.ascontiguousarray(grad[:, k]),
                            term_features,
                            n_inner_bags,
                            rng,
                            Native.CreateBoosterFlags_Default,
                            "rmse",
                            develop.get_option("acceleration"),
                            None,
                        )
                    )
                    for k in range(n_outputs)
                ]
                if model is None:
                    model = [
                        np.zeros((*shape, n_outputs), np.float64)
                        for shape in boosters[0]._term_shapes
                    ]

                for term_idx in chunk:
                    flags = Native.TermBoostFlags_Default | missing_flag
                    if is_smoothing and (
                        nominal_smoothing or not term_has_nominal[term_idx]
                    ):
                        flags |= Native.TermBoostFlags_RandomSplits
                    monotone = (
                        None
                        if monotone_constraints is None
                        else monotone_constraints[term_idx]
                    )
                    update = np.empty_like(model[term_idx])
                    for k, booster in enumerate(boosters):
                        booster.generate_term_update(
                            rng,
                            term_idx=term_idx,
                            term_boost_flags=flags,
                            learning_rate=term_learning_rate[term_idx],
                            min_samples_leaf=term_min_samples_leaf[term_idx],
                            min_hessian=min_hessian,
                            reg_alpha=reg_alpha,
                            reg_lambda=term_reg_lambda[term_idx],
                            max_delta_step=max_delta_step,
                            min_cat_samples=min_cat_samples,
                            cat_smooth=cat_smooth,
                            max_cat_threshold=develop.get_option("max_cat_threshold"),
                            cat_include=develop.get_option("cat_include"),
                            max_leaves=max_leaves,
                            monotone_constraints=monotone,
                        )
                        update[..., k] = booster.get_term_update()
                        if len(chunk) > 1:
                            # keep the booster's residual in sync so that the
                            # next term fits what this term left over
                            booster.apply_term_update()
                    model[term_idx] += update
                    scores += update[term_bin_indexes[term_idx]]

        assert model is not None  # created by the first booster of the round
        metric = np.nan
        if use_early_stopping and not is_smoothing:
            metric = float(objective.metric(val_target, scores[val_idx], val_weight))
            tolerance = abs(best_metric) * early_stopping_tolerance
            if not np.isfinite(tolerance):
                tolerance = 0.0
            if metric < best_metric - tolerance or best_model is None:
                best_metric = min(metric, best_metric)
                best_model = [t.copy() for t in model]
                best_round = round_idx + 1
                rounds_since_best = 0
            else:
                rounds_since_best += 1

        if callback is not None:
            action = _coerce_callback_action(
                callback(bag=bag_idx, stage=stage, step=round_idx + 1, metric=metric)
            )
            if action is CallbackAction.STOP_ALL:
                stop_all = True
                break
            if action is CallbackAction.STOP_CURRENT:
                break

        if use_early_stopping and rounds_since_best >= early_stopping_rounds:
            break

    if best_model is not None:
        return best_model, best_round, stop_all
    assert model is not None  # at least one round with at least one term ran
    return model, round_idx + 1, stop_all


def rank_interactions_python_objective(
    *,
    objective: PythonObjective,
    target: Any,
    scores: npt.NDArray[np.float64],
    dataset: Any,
    train_idx: npt.NDArray[np.int64],
    n_all: int,
    candidate_pairs: list[tuple[int, int]],
    min_samples_leaf: int,
    min_hessian: float,
    reg_alpha: float,
    reg_lambda: float,
    max_delta_step: float,
    max_cardinality: int,
):
    """FAST interaction strengths on the Python gradient, summed over outputs."""
    grad = _check_gradient(
        objective.gradient(target[train_idx], scores[train_idx]),
        len(train_idx),
        scores.shape[1],
    )
    bag = _make_bag(n_all, train_idx)
    strengths = np.zeros(len(candidate_pairs), np.float64)
    flags = Native.CalcInteractionFlags_Default
    if develop.get_option("full_interaction"):
        flags |= Native.CalcInteractionFlags_Full
    for k in range(grad.shape[1]):
        with InteractionDetector(
            dataset,
            None,
            bag,
            np.ascontiguousarray(grad[:, k]),
            Native.CreateInteractionFlags_Default,
            "rmse",
            develop.get_option("acceleration"),
            None,
        ) as detector:
            for i, pair in enumerate(candidate_pairs):
                strengths[i] += detector.calc_interaction_strength(
                    pair,
                    flags,
                    max_cardinality,
                    min_samples_leaf,
                    min_hessian,
                    reg_alpha,
                    reg_lambda,
                    max_delta_step,
                )
    return strengths
