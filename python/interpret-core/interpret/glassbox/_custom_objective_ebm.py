# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

"""Multi-output EBM trained on an objective defined in Python.

See :mod:`interpret.glassbox._ebm_core._python_objective` for how the Python
gradient is handed to libebm without changing the native code.
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ..core._sklearn import _SKBaseEstimator, _SKNotFittedError
from ..utils._clean_simple import clean_dimensions
from ..utils._clean_x import preclean_X
from ..utils._histogram import make_all_histogram_edges
from ..utils._native import Native
from ..utils._seed import normalize_seed
from ._ebm import _clean_exclude, clean_interactions
from ._ebm_core._bin import eval_terms, make_bin_weights
from ._ebm_core._compressed_dataset import bin_native_by_dimension
from ._ebm_core._preprocessor import construct_bins
from ._ebm_core._python_objective import (
    PythonObjective,
    _term_scores,
    boost_python_objective,
    rank_interactions_python_objective,
)
from ._ebm_core._shared_dataset import SharedDataset
from ._ebm_core._utils import (
    generate_term_names,
    make_bag,
    order_terms,
    process_bag_terms,
    remove_extra_bins,
)

_log = logging.getLogger(__name__)

_MAX_CARDINALITY = 1048576


def _resolve_feature_idx(feature, n_features, feature_map):
    if isinstance(feature, float):
        if not feature.is_integer():
            msg = f"interaction feature index {feature} is not an integer."
            raise ValueError(msg)
        feature = int(feature)
    if isinstance(feature, (int, np.integer)):
        idx = int(feature) + n_features if feature < 0 else int(feature)
        if not 0 <= idx < n_features:
            msg = f"interaction feature index {feature} out of range of the features."
            raise ValueError(msg)
        return idx
    if isinstance(feature, str):
        idx = feature_map.get(feature)
        if idx is None:
            msg = f'interaction feature "{feature}" not in the list of feature names.'
            raise ValueError(msg)
        return idx
    msg = f'interaction feature "{feature}" has unsupported type {type(feature)}.'
    raise ValueError(msg)


class CustomObjectiveEBM(_SKBaseEstimator):
    """Explainable Boosting Machine trained on a loss defined in Python.

    The model has one additive model per output::

        s_k(x) = intercept_k + sum_j f_jk(x_j) + sum_(i,j) f_ijk(x_i, x_j)

    and is boosted on ``objective.gradient``. The trees are grown by libebm,
    so binning, splitting, regularization, smoothing, monotonicity and
    interaction detection behave like a regular EBM. Only the loss lives in
    Python. See :class:`interpret.glassbox.SPOPlusEBM` for the SPO+ objective.

    The term tensors in ``term_scores_`` have a trailing dimension of size
    ``n_outputs_``. Use :meth:`to_ebm` to obtain an
    :class:`ExplainableBoostingRegressor` for one output and use the usual
    explanation and visualization tools on it.

    Args:
        objective: A :class:`PythonObjective` instance.
        feature_names: List of feature names.
        feature_types: List of feature types, as for EBMs.
        max_bins: Max number of bins per feature for the main effects stage.
        max_interaction_bins: Max number of bins per feature for interactions.
        interactions: 0 (no pairs), a number or "Nx" string for automatic FAST
            selection on the Python gradient, or an explicit list of pairs.
        exclude: Features or terms to exclude, as for EBMs.
        validation_size: Validation fraction (or count) per outer bag, used
            for early stopping on ``objective.metric``. 0 turns it off.
        outer_bags: Number of outer bags. The bagged models are averaged.
        inner_bags: Number of inner bags (0 turns inner bagging off).
        learning_rate: Step size of each boosting update.
        smoothing_rounds: Initial rounds with random splits (smoother shapes).
            No early stopping during these rounds.
        interaction_smoothing_rounds: Smoothing rounds for the pairs stage.
        max_rounds: Maximum number of rounds per stage. One round visits every
            term once.
        early_stopping_rounds: Stop after this many rounds without improvement
            on the validation metric. 0 turns it off.
        early_stopping_tolerance: Relative improvement that counts as progress.
        subsample: Fraction of the training rows on which the gradient is
            computed each round (stochastic gradient boosting). Values below
            1 reduce the number of expensive gradient evaluations.
        gradient_refresh: "round" computes the gradient once per round and
            fits the terms one after another to it. "term" recomputes it
            before every term, as native EBMs do, at the cost of one gradient
            evaluation per term.
        min_samples_leaf: Minimum samples per leaf.
        min_hessian: Minimum hessian per leaf (the hessian of the internal
            rmse step is the sample weight).
        reg_alpha: L1 regularization.
        reg_lambda: L2 regularization.
        max_delta_step: Max absolute leaf update. 0 means unconstrained.
        min_cat_samples: Minimum samples for a category to be treated separately.
        cat_smooth: Smoothing for categorical features.
        missing: Missing value handling: "low", "high", "separate" or "gain".
        max_leaves: Max leaves per tree.
        monotone_constraints: Per-feature monotonicity (+1, -1 or 0). The
            same constraint applies to all outputs.
        callback: Optional ``fn(*, bag, stage, step, metric)`` called after
            every round. Return a :class:`CallbackAction` (or its string
            value) to stop early.
        random_state: Seed for reproducibility. None for random.
    """

    def __init__(
        self,
        objective: PythonObjective | None = None,
        *,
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
        self.objective = objective
        self.feature_names = feature_names
        self.feature_types = feature_types
        self.max_bins = max_bins
        self.max_interaction_bins = max_interaction_bins
        self.interactions = interactions
        self.exclude = exclude
        self.validation_size = validation_size
        self.outer_bags = outer_bags
        self.inner_bags = inner_bags
        self.learning_rate = learning_rate
        self.smoothing_rounds = smoothing_rounds
        self.interaction_smoothing_rounds = interaction_smoothing_rounds
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_tolerance = early_stopping_tolerance
        self.subsample = subsample
        self.gradient_refresh = gradient_refresh
        self.min_samples_leaf = min_samples_leaf
        self.min_hessian = min_hessian
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step
        self.min_cat_samples = min_cat_samples
        self.cat_smooth = cat_smooth
        self.missing = missing
        self.max_leaves = max_leaves
        self.monotone_constraints = monotone_constraints
        self.callback = callback
        self.random_state = random_state

    # ------------------------------------------------------------------ hooks

    def _get_objective(self) -> PythonObjective:
        if not isinstance(self.objective, PythonObjective):
            msg = "objective must be an instance of PythonObjective"
            raise ValueError(msg)
        return self.objective

    # -------------------------------------------------------------------- fit

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        init_score: Any = None,
    ) -> CustomObjectiveEBM:
        """Fit the model.

        Args:
            X: Training data of shape (n_samples, n_features).
            y: Target as understood by ``objective.prepare_target``.
            sample_weight: Optional per-sample weights.
            init_score: Optional per-sample starting scores of shape
                (n_samples, n_outputs), or a fitted model whose ``predict(X)``
                returns them. The same must be passed to :meth:`predict`.

        Returns:
            Itself.
        """
        objective = self._get_objective()
        target = objective.prepare_target(y)
        return self._fit_target(X, target, objective, sample_weight, init_score)

    def _check_params(self):
        if int(self.outer_bags) != self.outer_bags or self.outer_bags < 1:
            msg = "outer_bags must be an integer >= 1"
            raise ValueError(msg)
        if int(self.max_rounds) != self.max_rounds or self.max_rounds < 0:
            msg = "max_rounds must be a non-negative integer"
            raise ValueError(msg)
        if not self.learning_rate > 0:
            msg = "learning_rate must be a positive number"
            raise ValueError(msg)
        if not 0.0 < self.subsample <= 1.0:
            msg = "subsample must be in (0, 1]"
            raise ValueError(msg)
        if self.gradient_refresh not in ("round", "term"):
            msg = "gradient_refresh must be 'round' or 'term'"
            raise ValueError(msg)
        for name in ("smoothing_rounds", "interaction_smoothing_rounds"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, (int, np.integer)):
                msg = f"{name} must be an integer for CustomObjectiveEBM"
                raise ValueError(msg)
        if self.validation_size is None or self.validation_size < 0:
            msg = "validation_size must be non-negative"
            raise ValueError(msg)

    def _clean_init_score(self, X, init_score, n_samples, n_outputs):
        if init_score is None:
            return None
        if hasattr(init_score, "predict"):
            init_score = init_score.predict(X)
        init_score = np.asarray(init_score, dtype=np.float64)
        if init_score.ndim == 1 and n_outputs == 1:
            init_score = init_score.reshape(-1, 1)
        if init_score.shape != (n_samples, n_outputs):
            msg = f"init_score has shape {init_score.shape}, expected {(n_samples, n_outputs)}"
            raise ValueError(msg)
        return init_score

    def _fit_target(self, X, target, objective, sample_weight, init_score):
        self._check_params()
        native = Native.get_native_singleton()

        n_samples = len(target)
        if n_samples == 0:
            msg = "y cannot have 0 samples"
            raise ValueError(msg)
        n_outputs = objective.n_outputs(target)

        if sample_weight is not None:
            sample_weight = clean_dimensions(sample_weight, "sample_weight")
            if sample_weight.ndim != 1 or len(sample_weight) != n_samples:
                msg = "sample_weight must be 1 dimensional with one entry per sample"
                raise ValueError(msg)
            sample_weight = sample_weight.astype(np.float64, copy=False)

        X, n_samples = preclean_X(X, self.feature_names, self.feature_types, n_samples)
        init_score = self._clean_init_score(X, init_score, n_samples, n_outputs)

        # the native datasets carry a target of zeros, see _python_objective
        y_zero = np.zeros(n_samples, np.float64)

        seed = normalize_seed(self.random_state)
        (
            feature_names_in,
            feature_types_in,
            bins,
            _,
            feature_bounds,
            histogram_weights,
            missing_val_counts,
            unique_val_counts,
            _,
        ) = construct_bins(
            X=X,
            y=y_zero,
            sample_weight=sample_weight,
            feature_names_given=self.feature_names,
            feature_types_given=self.feature_types,
            max_bins_leveled=[self.max_bins, self.max_interaction_bins],
            seed=seed,
        )
        n_features_in = len(bins)
        feature_map = dict(zip(feature_names_in, range(n_features_in), strict=True))

        if np.count_nonzero(missing_val_counts):
            _log.warning(
                "Missing values detected. They are scored by the missing bin of each term."
            )

        exclude = self.exclude
        if exclude is None:
            exclude = set()
            main_terms = [(i,) for i in range(n_features_in)]
        elif exclude == "mains":
            exclude = set()
            main_terms = []
        else:
            exclude = _clean_exclude(exclude, feature_map)
            main_terms = [(i,) for i in range(n_features_in) if (i,) not in exclude]

        monotone = self.monotone_constraints
        if monotone is not None and len(monotone) != n_features_in:
            msg = f"There are {n_features_in} features, so monotone_constraints must have the same length, but it is {len(monotone)}."
            raise ValueError(msg)

        def term_monotone(terms):
            if monotone is None:
                return None
            return [np.array([monotone[i] for i in fs], np.int32) for fs in terms]

        rng = native.branch_rng(native.create_rng(seed))
        np_rng = np.random.default_rng(None if seed is None else seed & 0xFFFFFFFF)

        bags = []
        bag_rngs = []
        for _ in range(self.outer_bags):
            bag_rng = native.branch_rng(rng)
            bag = make_bag(
                y_zero, Native.Task_Regression, self.validation_size, bag_rng, False
            )
            all_idx = np.arange(n_samples)
            if bag is None:
                train_idx, val_idx = all_idx, all_idx[:0]
            else:
                train_idx, val_idx = all_idx[bag > 0], all_idx[bag < 0]
            bags.append((train_idx, val_idx))
            bag_rngs.append(bag_rng)

        bag_weights = np.array(
            [
                len(tr) if sample_weight is None else sample_weight[tr].sum()
                for tr, _ in bags
            ],
            np.float64,
        )

        base = np.zeros((n_samples, n_outputs), np.float64)
        if init_score is not None:
            base += init_score
        bagged_intercept = np.empty((self.outer_bags, n_outputs), np.float64)
        for b, (train_idx, _) in enumerate(bags):
            bagged_intercept[b] = np.asarray(
                objective.init_score(
                    target[train_idx],
                    None if sample_weight is None else sample_weight[train_idx],
                ),
                np.float64,
            ).reshape(n_outputs)

        boost_kwargs = {
            "objective": objective,
            "target": target,
            "sample_weight": sample_weight,
            "learning_rate": float(self.learning_rate),
            "nominal_smoothing": True,
            "early_stopping_rounds": int(self.early_stopping_rounds or 0),
            "early_stopping_tolerance": float(self.early_stopping_tolerance or 0.0),
            "subsample": float(self.subsample),
            "gradient_refresh": self.gradient_refresh,
            "n_inner_bags": int(self.inner_bags or 0),
            "min_samples_leaf": int(self.min_samples_leaf),
            "min_hessian": float(self.min_hessian),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
            "max_delta_step": float(self.max_delta_step),
            "min_cat_samples": int(self.min_cat_samples),
            "cat_smooth": float(self.cat_smooth),
            "missing": self.missing,
            "max_leaves": int(self.max_leaves),
            "callback": self.callback,
        }

        best_iteration = [[], []]
        models = [[] for _ in range(self.outer_bags)]
        term_features = list(main_terms)
        stop_all = False

        # ---------------------------------------------------------- mains
        with SharedDataset() as shared:
            bin_native_by_dimension(
                Native.Task_Regression,
                1,
                bins,
                X,
                y_zero,
                sample_weight,
                feature_names_in,
                feature_types_in,
                shared,
            )
            nominals = native.extract_nominals(shared.dataset)
            main_bin_indexes = list(
                eval_terms(
                    X, n_samples, feature_names_in, feature_types_in, bins, main_terms
                )
            )
            for b, (train_idx, val_idx) in enumerate(bags):
                if stop_all:
                    # a callback requested STOP_ALL in an earlier bag
                    models[b] = [np.zeros_like(t) for t in models[0]]
                    best_iteration[0].append(0)
                    continue
                model, best_round, stop_all = boost_python_objective(
                    base_scores=base + bagged_intercept[b],
                    dataset=shared.dataset,
                    term_features=main_terms,
                    term_bin_indexes=main_bin_indexes,
                    nominals=nominals,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    rng=bag_rngs[b],
                    np_rng=np_rng,
                    bag_idx=b,
                    stage=0,
                    max_rounds=int(self.max_rounds),
                    smoothing_rounds=int(self.smoothing_rounds or 0),
                    monotone_constraints=term_monotone(main_terms),
                    **boost_kwargs,
                )
                models[b] = model
                best_iteration[0].append(best_round)

        # ---------------------------------------------------------- pairs
        interactions = clean_interactions(self.interactions, n_features_in)
        pair_terms: list[tuple[int, ...]] = []
        if interactions != 0 and not stop_all and self.max_rounds > 0:
            with SharedDataset() as shared:
                bin_native_by_dimension(
                    Native.Task_Regression,
                    2,
                    bins,
                    X,
                    y_zero,
                    sample_weight,
                    feature_names_in,
                    feature_types_in,
                    shared,
                )
                nominals = native.extract_nominals(shared.dataset)

                bag_scores = [
                    base
                    + bagged_intercept[b]
                    + _term_scores(models[b], main_bin_indexes, n_samples, n_outputs)
                    for b in range(self.outer_bags)
                ]

                if isinstance(interactions, int):
                    excluded_features = (
                        set()
                        if monotone is None
                        else {i for i, v in enumerate(monotone) if v != 0}
                    )
                    candidates = [
                        pair
                        for pair in combinations(range(n_features_in), 2)
                        if pair not in exclude
                        and not any(i in excluded_features for i in pair)
                    ]
                    mean_rank: dict[tuple[int, ...], float] = {}
                    for b, (train_idx, _) in enumerate(bags):
                        strengths = rank_interactions_python_objective(
                            objective=objective,
                            target=target,
                            scores=bag_scores[b],
                            dataset=shared.dataset,
                            train_idx=train_idx,
                            n_all=n_samples,
                            candidate_pairs=candidates,
                            min_samples_leaf=int(self.min_samples_leaf),
                            min_hessian=float(self.min_hessian),
                            reg_alpha=float(self.reg_alpha),
                            reg_lambda=float(self.reg_lambda),
                            max_delta_step=float(self.max_delta_step),
                            max_cardinality=_MAX_CARDINALITY,
                        )
                        ranked = sorted(
                            zip(strengths, candidates, strict=True),
                            key=lambda t: (-t[0], t[1]),
                        )
                        for rank, (_, pair) in enumerate(ranked):
                            old = mean_rank.get(pair, 0.0)
                            mean_rank[pair] = old + (rank - old) / (b + 1)
                    pair_terms = heapq.nsmallest(
                        interactions, mean_rank, key=lambda p: (mean_rank[p], p)
                    )
                else:
                    seen = set()
                    for features in interactions:
                        idxs = tuple(
                            _resolve_feature_idx(f, n_features_in, feature_map)
                            for f in features
                        )
                        key = tuple(sorted(idxs))
                        if key not in seen and key not in exclude:
                            seen.add(key)
                            pair_terms.append(idxs)

                if len(pair_terms) != 0:
                    pair_bin_indexes = list(
                        eval_terms(
                            X,
                            n_samples,
                            feature_names_in,
                            feature_types_in,
                            bins,
                            pair_terms,
                        )
                    )
                    for b, (train_idx, val_idx) in enumerate(bags):
                        if stop_all:
                            break
                        model, best_round, stop_all = boost_python_objective(
                            base_scores=bag_scores[b],
                            dataset=shared.dataset,
                            term_features=pair_terms,
                            term_bin_indexes=pair_bin_indexes,
                            nominals=nominals,
                            train_idx=train_idx,
                            val_idx=val_idx,
                            rng=bag_rngs[b],
                            np_rng=np_rng,
                            bag_idx=b,
                            stage=1,
                            max_rounds=int(self.max_rounds),
                            smoothing_rounds=int(
                                self.interaction_smoothing_rounds or 0
                            ),
                            monotone_constraints=term_monotone(pair_terms),
                            **boost_kwargs,
                        )
                        models[b].extend(model)
                        best_iteration[1].append(best_round)
                    term_features.extend(pair_terms)
                    # bags skipped after a STOP_ALL get zero pair terms
                    for b in range(self.outer_bags):
                        if len(models[b]) < len(term_features):
                            models[b].extend(
                                np.zeros_like(t) for t in models[0][len(models[b]) :]
                            )

        if self.max_rounds == 0 or len(term_features) == 0:
            models = [[] for _ in range(self.outer_bags)]
            term_features = []

        if len(best_iteration[1]) == 0:
            best_iteration = best_iteration[:1]

        # ----------------------------------------------------- post-process
        remove_extra_bins(term_features, bins)
        bagged_scores = [
            np.array([models[b][t] for b in range(self.outer_bags)], np.float64)
            for t in range(len(term_features))
        ]
        if len(term_features) != 0:
            term_features, bagged_scores = order_terms(term_features, bagged_scores)

        histogram_edges = make_all_histogram_edges(feature_bounds, histogram_weights)
        bin_weights = make_bin_weights(
            X,
            n_samples,
            sample_weight,
            feature_names_in,
            feature_types_in,
            bins,
            term_features,
        )

        # center every term (per output) and move the means into the intercept.
        # process_terms is not used because it applies the multiclass softmax
        # normalization to a 2-D intercept, which is wrong for regression outputs.
        for b in range(self.outer_bags):
            term_scores_bag = [scores[b] for scores in bagged_scores]
            intercept_bag = bagged_intercept[b]
            process_bag_terms(intercept_bag, term_scores_bag, bin_weights)
            for t in range(len(term_features)):
                bagged_scores[t][b] = term_scores_bag[t]

        term_scores = [native.safe_mean(s, bag_weights) for s in bagged_scores]
        standard_deviations = [
            native.safe_stddev(s, bag_weights) for s in bagged_scores
        ]
        intercept = native.safe_mean(bagged_intercept, bag_weights)

        # range of the fitted scores, used for graph bounds in to_ebm
        fitted = np.tile(intercept, (n_samples, 1))
        fitted += _term_scores(
            term_scores,
            list(
                eval_terms(
                    X,
                    n_samples,
                    feature_names_in,
                    feature_types_in,
                    bins,
                    term_features,
                )
            ),
            n_samples,
            n_outputs,
        )

        self.n_features_in_ = n_features_in
        self.n_outputs_ = n_outputs
        self.feature_names_in_ = feature_names_in
        self.feature_types_in_ = feature_types_in
        self.bins_ = bins
        self.feature_bounds_ = feature_bounds
        self.histogram_edges_ = histogram_edges
        self.histogram_weights_ = histogram_weights
        self.unique_val_counts_ = unique_val_counts
        self.term_features_ = term_features
        self.term_names_ = generate_term_names(feature_names_in, term_features)
        self.bin_weights_ = bin_weights
        self.bagged_scores_ = bagged_scores
        self.term_scores_ = term_scores
        self.standard_deviations_ = standard_deviations
        self.intercept_ = intercept
        self.bagged_intercept_ = bagged_intercept
        self.bag_weights_ = bag_weights
        self.best_iteration_ = np.array(best_iteration, np.int64)
        self.link_ = "identity"
        self.link_param_ = np.nan
        self.min_score_ = fitted.min(axis=0)
        self.max_score_ = fitted.max(axis=0)
        return self

    # --------------------------------------------------------------- predict

    def _check_fitted(self):
        if not hasattr(self, "bins_"):
            msg = "This model has not been fitted yet. Call 'fit' first."
            raise _SKNotFittedError(msg)

    def predict(self, X: Any, init_score: Any = None) -> npt.NDArray[np.float64]:
        """Predict scores of shape (n_samples, n_outputs).

        Args:
            X: Samples.
            init_score: The same kind of init_score that was given to fit.

        Returns:
            Predicted scores.
        """
        self._check_fitted()
        X, n_samples = preclean_X(X, self.feature_names_in_, self.feature_types_in_)
        scores = np.tile(self.intercept_, (n_samples, 1))
        if n_samples > 0:
            scores += _term_scores(
                self.term_scores_,
                list(
                    eval_terms(
                        X,
                        n_samples,
                        self.feature_names_in_,
                        self.feature_types_in_,
                        self.bins_,
                        self.term_features_,
                    )
                ),
                n_samples,
                self.n_outputs_,
            )
        init_score = self._clean_init_score(X, init_score, n_samples, self.n_outputs_)
        if init_score is not None:
            scores += init_score
        return scores

    def eval_terms(self, X: Any) -> npt.NDArray[np.float64]:
        """Per-term contributions of shape (n_samples, n_terms, n_outputs)."""
        self._check_fitted()
        X, n_samples = preclean_X(X, self.feature_names_in_, self.feature_types_in_)
        out = np.empty(
            (n_samples, len(self.term_features_), self.n_outputs_), np.float64
        )
        for t, bin_indexes in enumerate(
            eval_terms(
                X,
                n_samples,
                self.feature_names_in_,
                self.feature_types_in_,
                self.bins_,
                self.term_features_,
            )
        ):
            out[:, t, :] = self.term_scores_[t][bin_indexes]
        return out

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Negative ``objective.metric`` (higher is better, as sklearn expects)."""
        objective = self._get_objective()
        target = objective.prepare_target(y)
        return -float(objective.metric(target, self.predict(X), sample_weight))

    # ---------------------------------------------------------- explanations

    def to_ebm(self, output: int = 0):
        """Return an :class:`ExplainableBoostingRegressor` for one output.

        The returned model predicts ``predict(X)[:, output]`` and supports all
        EBM tools, e.g. ``explain_global``, ``explain_local``, ``show`` or
        ``term_importances``.

        Args:
            output: Index of the output (e.g. the cost coordinate).
        """
        from ._ebm import ExplainableBoostingRegressor  # noqa: PLC0415

        self._check_fitted()
        if not 0 <= output < self.n_outputs_:
            msg = f"output must be in [0, {self.n_outputs_})"
            raise ValueError(msg)

        ebm = ExplainableBoostingRegressor(
            feature_names=list(self.feature_names_in_),
            feature_types=list(self.feature_types_in_),
            interactions=0,
            outer_bags=self.outer_bags,
        )
        ebm.n_features_in_ = self.n_features_in_
        ebm.feature_names_in_ = list(self.feature_names_in_)
        ebm.feature_types_in_ = list(self.feature_types_in_)
        ebm.bins_ = self.bins_
        ebm.feature_bounds_ = self.feature_bounds_
        ebm.histogram_edges_ = self.histogram_edges_
        ebm.histogram_weights_ = self.histogram_weights_
        ebm.unique_val_counts_ = self.unique_val_counts_
        ebm.term_features_ = list(self.term_features_)
        ebm.term_names_ = list(self.term_names_)
        ebm.bin_weights_ = self.bin_weights_
        ebm.bagged_scores_ = [s[..., output].copy() for s in self.bagged_scores_]
        ebm.term_scores_ = [s[..., output].copy() for s in self.term_scores_]
        ebm.standard_deviations_ = [
            s[..., output].copy() for s in self.standard_deviations_
        ]
        ebm.intercept_ = float(self.intercept_[output])
        ebm.bagged_intercept_ = self.bagged_intercept_[:, output].copy()
        ebm.bag_weights_ = self.bag_weights_
        ebm.best_iteration_ = self.best_iteration_
        ebm.link_ = "identity"
        ebm.link_param_ = np.nan
        ebm.min_target_ = float(self.min_score_[output])
        ebm.max_target_ = float(self.max_score_[output])
        return ebm

    def explain_global(self, name: str | None = None, output: int = 0):
        """Global explanation of one output. See :meth:`to_ebm`."""
        return self.to_ebm(output).explain_global(name=name)

    def explain_local(
        self, X: Any, y: Any = None, name: str | None = None, output: int = 0
    ):
        """Local explanation of one output. ``y`` is the target of that output."""
        return self.to_ebm(output).explain_local(X, y, name=name)

    def term_importances(self, importance_type: str = "avg_weight"):
        """Term importances of shape (n_terms, n_outputs)."""
        self._check_fitted()
        return np.stack(
            [
                self.to_ebm(k).term_importances(importance_type)
                for k in range(self.n_outputs_)
            ],
            axis=1,
        ).reshape(len(self.term_features_), self.n_outputs_)
