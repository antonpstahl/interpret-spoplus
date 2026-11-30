# Architecture of the SPO+ extension

An EBM is trained on the SPO+ loss of a downstream optimization problem. The loss and its gradient live in Python; the trees are still grown by libebm. The solver is pluggable, and not a single line of the C++ core was changed.

## Core idea: the RMSE identity

```
∇ RMSE = ŝ − y
y = 0,  ŝ_init = g    ⇒    libebm boosts on g
```

libebm only knows the objectives compiled into it and has no entry point for external gradients. If the dataset is built with target `y = 0` and the Python gradient `g` is passed as `init_scores` to an `rmse` booster, libebm sees exactly `g`. Each leaf then receives the update `−lr · Σwg / Σw`. Binning, split finding, regularization, smoothing, monotonicity and FAST all stay native.

## Components and boundaries

![Components of the SPO+ extension](img/architecture_components.svg)

Dependencies point inward: the engine only knows `PythonObjective`, and `SPOPlusObjective` only knows `OptimizationSolver`. Gurobi is one adapter among several. The optimal solutions `w*(c)` of the true costs are computed once before training. Only existing C calls cross the ctypes boundary.

## One boosting round

![One boosting round](img/architecture_boosting_round.svg)

With `gradient_refresh="round"` the gradient is computed once per round, i.e. one solve per training row. The terms are then fitted one after another to what remains of that gradient. With `"term"` the problems are solved again before every term, as in the native EBM. For MSE both modes reproduce the native result exactly.


## Extending

A different solver needs two things:

```python
class MySolver(OptimizationSolver):
    sense = "min"

    def solve(self, cost):
        return argmin_w(cost)  # e.g. Pyomo, OR-Tools


SPOPlusEBM(MySolver()).fit(X, C)
```

A different loss needs a gradient and a loss in Python; libebm does the boosting:

```python
class MyLoss(PythonObjective):
    def gradient(self, target, scores):
        return ...  # (n, d)

    def loss(self, target, scores, sample_weight=None):
        return ...  # float


CustomObjectiveEBM(MyLoss()).fit(X, Y)
```

## Alternatives considered

| Option | Why not |
| --- | --- |
| SPO+ as a C++ objective in libebm | The solver would have to be called from C++, either with Gurobi as a C dependency or through a callback across the C ABI. It would also require changes to the zone architecture and builds for every SIMD variant. |
| Reimplementing the trees in Python | This would duplicate binning compatibility, split finding, missing-value handling and interactions, and it would be slower. |
| Extending `ExplainableBoostingRegressor` | Its `fit` is tightly coupled to the native objectives and expects a one-dimensional target. A separate estimator with a bridge through `to_ebm(k)` keeps both sides cleanly separated. |

## Limitations

- As with every SPO+ training method, each gradient evaluation solves one optimization problem per sample, so solver calls dominate the runtime. Here that means n problems per round, plus n_val for early stopping. Gradient-descent training of SPO+ (e.g. in PyEPO) has the same cost per sample, just spread over mini-batches; `subsample < 1` is the boosting counterpart.
- Only the gradient is used, no Hessian. For SPO+ nothing is lost, because the loss is piecewise linear.
- There is one booster per cost component, i.e. d boosters per gradient update. Creating a booster takes about 0.07 ms and is negligible.
- There are no greedy rounds, only cyclic ones. Outer bags run sequentially because Gurobi models cannot be passed between processes.

## Files

| File | Contents |
| --- | --- |
| `python/interpret-core/interpret/glassbox/_ebm_core/_python_objective.py` | Hook base class, RMSE bridge, boosting loop, FAST |
| `python/interpret-core/interpret/glassbox/_custom_objective_ebm.py` | Generic multi-output EBM, `to_ebm` |
| `python/interpret-core/interpret/glassbox/_spoplus.py` | SPO+ loss, regret, `SPOPlusEBM` |
| `python/interpret-core/interpret/glassbox/_opt_solvers.py` | Solver port and adapters |
| `python/interpret-core/tests/glassbox/ebm/test_spoplus.py` | 14 tests |
| `examples/spoplus/shortest_path_ebm_mse_vs_spoplus.ipynb` | The pre-study with an EBM instead of the linear model |
