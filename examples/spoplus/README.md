# SPO+ training for EBMs

Example and design notes for `SPOPlusEBM` and `CustomObjectiveEBM`: EBMs trained on a loss defined in Python, here the SPO+ loss of a downstream optimization problem (Elmachtoub & Grigas, *Smart "Predict, then Optimize"*, Management Science 2022). libebm is unchanged.

| File | Contents |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the Python gradient reaches libebm, components, design decisions, limitations |
| [shortest_path_ebm_mse_vs_spoplus.ipynb](shortest_path_ebm_mse_vs_spoplus.ipynb) | EBM trained with MSE vs. SPO+ on a PyEPO shortest-path problem: regret, MSE, permutation feature importance, the EBM's own importance, shape functions. All outputs are saved; the notebook is meant to be read, running it is optional. |
| `results/` | Created by the notebook: cached results (not tracked, `*.csv` is ignored). Delete to recompute. |
| `img/` | Diagrams used in ARCHITECTURE.md |

## Minimal usage

```python
from interpret.glassbox import SPOPlusEBM, GurobiSolver, ScipySolver

solver = ScipySolver(
    A_eq=A, b_eq=b, bounds=(0, 1)
)  # or GurobiSolver(model, x), EnumerationSolver, CallableSolver
model = SPOPlusEBM(solver).fit(X, C)  # C: true cost vectors, shape (n_samples, n_vars)

model.predict(X)  # predicted costs
model.decide(X)  # optimal decisions for the predicted costs
model.regret(X, C)  # normalized decision regret
model.to_ebm(k)  # regular ExplainableBoostingRegressor for cost component k
```

## Running the notebook (optional)

The package and its tests need no solver license. The notebook reuses the data generator and evaluation code of a pre-study with a linear model, [FeatureSelection-XAI-SPOPlus-MSE](https://github.com/antonpstahl/FeatureSelection-XAI-SPOPlus-MSE) (`src/prestudy.py`), so that both studies use identical data and metrics. To run it:

1. Clone that repository next to this one, or set `PRESTUDY_SRC` to its `src/` folder.
2. Install its dependencies (`pyepo`, `gurobipy`, `torch`, `scipy`, `matplotlib`, `pandas`) plus `joblib`. The pip `gurobipy` ships a size-limited license that is enough for the 5×5 grid.
3. Build libebm (`./build.sh`) and start Jupyter. The notebook adds `python/interpret-core` of this repository to the path.
