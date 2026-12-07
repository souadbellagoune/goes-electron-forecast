"""Train and evaluate forecast models for the GOES >2 MeV electron flux.

Forecast: daily mean log10 flux, 1, 2 and 3 days ahead, issued at the end of day t.

Split (chronological, no shuffling):
  train      2018-2022
  validation 2023       (used only to pick hyperparameters)
  test       2024       (touched once, includes the May 2024 superstorm)

Models:
  persistence   tomorrow = today
  ridge         linear regression with L2 penalty
  gbm           gradient-boosted trees (scikit-learn HistGradientBoosting)
  mlp           small neural network (scikit-learn MLPRegressor)

Metrics, on all test days and on storm days (min Dst <= -50 nT in the window):
  RMSE   root mean square error, in log10 units
  PE     prediction efficiency, 1 - MSE / variance of observations
  r      Pearson correlation
  skill  1 - MSE / MSE(persistence)

Usage:
    python src/train_evaluate.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
HORIZONS = [1, 2, 3]
SEED = 0

TRAIN_END = "2022-12-31"
VAL_START, VAL_END = "2023-01-01", "2023-12-31"
TEST_START, TEST_END = "2024-01-01", "2024-12-31"


def feature_columns(df):
    skip = ("target_", "storm_", "Dst_min_today")
    return [c for c in df.columns if not c.startswith(skip)]


def make_models():
    """Small hyperparameter grids, chosen on the validation year."""
    return {
        "ridge": [make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in (0.1, 1, 10, 100)],
        "gbm": [HistGradientBoostingRegressor(max_iter=n, learning_rate=lr, max_leaf_nodes=l,
                                              l2_regularization=1.0, random_state=SEED)
                for n, lr, l in [(200, 0.05, 15), (400, 0.03, 15), (300, 0.05, 31)]],
        # Small neural network. With only ~2000 training days it overfits
        # easily, so the grid covers strong regularization and two ways of
        # scaling the inputs. The quantile transform bounds extreme storm values.
        "mlp": [make_pipeline(scaler(), MLPRegressor(hidden_layer_sizes=hs, alpha=a, max_iter=2000,
                                                     early_stopping=True, random_state=SEED))
                for scaler in (StandardScaler,
                               lambda: QuantileTransformer(output_distribution="normal", n_quantiles=200))
                for hs in ((16,), (32,), (64, 32))
                for a in (1e-2, 1e-1, 1.0, 10.0)],
    }


def metrics(y, yhat, ypers):
    mse = np.mean((y - yhat) ** 2)
    return {
        "n": int(len(y)),
        "RMSE": float(np.sqrt(mse)),
        "PE": float(1 - mse / np.var(y)),
        "r": float(np.corrcoef(y, yhat)[0, 1]),
        "skill_vs_persistence": float(1 - mse / np.mean((y - ypers) ** 2)),
    }


def main():
    RES.mkdir(exist_ok=True)
    df = pd.read_csv(PROC / "features.csv", index_col="time", parse_dates=True)
    X_cols = feature_columns(df)

    rows, preds, chosen, importances, val_rmse = [], {}, {}, {}, {}
    for h in HORIZONS:
        tgt = f"target_h{h}"
        data = df.dropna(subset=X_cols + [tgt])
        tr = data.loc[:TRAIN_END]
        va = data.loc[VAL_START:VAL_END]
        trva = data.loc[:VAL_END]
        te = data.loc[TEST_START:TEST_END]
        print(f"h={h}: train {len(tr)}, val {len(va)}, test {len(te)} days")

        pred_h = pd.DataFrame({"obs": te[tgt], "persistence": te["logF_lag0"],
                               "storm": te[f"storm_h{h}"], "Dst_min": te["Dst_min_today"]})
        for name, candidates in make_models().items():
            # Pick the candidate with the lowest validation error.
            # Models learn the change from today's flux, not the flux itself.
            # The mean flux level shifts from year to year (2024 was much
            # lower than 2018-2023), and the change is more stable.
            val_mse = []
            for m in candidates:
                m.fit(tr[X_cols], tr[tgt] - tr["logF_lag0"])
                pred_va = va["logF_lag0"] + m.predict(va[X_cols])
                val_mse.append(np.mean((pred_va - va[tgt]) ** 2))
            best = candidates[int(np.argmin(val_mse))]
            val_rmse[f"{name}_h{h}"] = float(np.sqrt(min(val_mse)))
            chosen[f"{name}_h{h}"] = str(best)
            # Refit on train + validation, then predict the test year once.
            best.fit(trva[X_cols], trva[tgt] - trva["logF_lag0"])
            pred_h[name] = te["logF_lag0"] + best.predict(te[X_cols])
            if name == "gbm" and h == 1:
                pi = permutation_importance(best, te[X_cols], te[tgt] - te["logF_lag0"], n_repeats=10,
                                            random_state=SEED, scoring="neg_mean_squared_error")
                importances = pd.Series(pi.importances_mean, index=X_cols).sort_values(ascending=False)
        preds[h] = pred_h

        for subset, mask in [("all", np.ones(len(te), bool)), ("storm", te[f"storm_h{h}"].to_numpy()),
                             ("quiet", ~te[f"storm_h{h}"].to_numpy())]:
            p = pred_h[mask]
            for model in ["persistence", "ridge", "gbm", "mlp"]:
                rows.append({"horizon_days": h, "subset": subset, "model": model,
                             **metrics(p["obs"].to_numpy(), p[model].to_numpy(),
                                       p["persistence"].to_numpy())})

    m = pd.DataFrame(rows)
    m.to_csv(RES / "metrics.csv", index=False)
    for h, p in preds.items():
        p.to_csv(RES / f"test_predictions_h{h}.csv")
    importances.to_csv(RES / "feature_importance_gbm_h1.csv", header=["importance"])
    (RES / "chosen_models.json").write_text(json.dumps(chosen, indent=2))
    (RES / "validation_rmse_2023.json").write_text(json.dumps(val_rmse, indent=2))

    # Readable summary table.
    with open(RES / "metrics.md", "w") as f:
        for subset in ["all", "storm", "quiet"]:
            t = m[m.subset == subset].pivot(index="model", columns="horizon_days",
                                            values=["RMSE", "PE", "skill_vs_persistence"])
            n = m[(m.subset == subset)].groupby("horizon_days")["n"].first().to_dict()
            f.write(f"### Test 2024, {subset} days (n = {n})\n\n")
            f.write(t.round(3).to_markdown() + "\n\n")
    print((RES / "metrics.md").read_text())
    print("Top features (GBM, 1 day ahead):")
    print(importances.head(10).round(4))


if __name__ == "__main__":
    main()
