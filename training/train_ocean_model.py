"""Train and evaluate the Oceanographic Rip-Current Risk Model.

By default, generates a reproducible physics-guided coastal dataset modeled
after NOAA/Lushine Rip Current Scale factors (clearly labeled in model metadata).
You can also pass real historical buoy/lifeguard rescue logs via:
    python training/train_ocean_model.py --csv data/real_rip_logs.csv --target risk_score

Outputs:
    models/ocean_risk_model.joblib
    reports/ocean_metrics.json
    reports/ocean_model_comparison.png
    reports/ocean_feature_importance.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import OCEAN_MODEL_PATH, REPORTS_DIR
from backend.ocean_engine import FEATURE_NAMES, compute_physics_features, physics_risk_formula


def generate_synthetic_dataset(n_samples: int = 3500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        shore_normal = float(rng.uniform(0, 360))
        wh = float(rng.lognormal(mean=0.15, sigma=0.52))
        wh = float(np.clip(wh, 0.15, 4.5))
        wp = float(np.clip(rng.normal(9.5, 3.2), 3.5, 20.0))
        w_dir = (shore_normal + float(rng.normal(0, 42))) % 360.0
        swh = float(np.clip(wh * rng.uniform(0.45, 0.92), 0.1, 4.0))
        swp = float(np.clip(wp * rng.uniform(0.95, 1.35), 4.0, 22.0))
        ws = float(np.clip(rng.gamma(shape=2.2, scale=2.6), 0.2, 22.0))
        wnd_dir = (shore_normal + float(rng.normal(0, 65))) % 360.0
        tide = float(rng.uniform(0.0, 1.0))

        feats = compute_physics_features(
            wave_height_m=wh,
            wave_period_s=wp,
            wave_direction_deg=w_dir,
            swell_wave_height_m=swh,
            swell_wave_period_s=swp,
            wind_speed_ms=ws,
            wind_direction_deg=wnd_dir,
            shore_normal_deg=shore_normal,
            tide_stage=tide,
        )
        score, _ = physics_risk_formula(feats)
        # Add realistic observation noise (local sandbar bathymetry variance)
        noisy_score = float(np.clip(score + rng.normal(0, 3.2), 0.0, 100.0))
        feats["risk_score"] = round(noisy_score, 2)
        rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV with FEATURE_NAMES + target column")
    parser.add_argument("--target", type=str, default="risk_score")
    parser.add_argument("--samples", type=int, default=3500)
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        dataset_label = f"csv:{Path(args.csv).name}"
    else:
        df = generate_synthetic_dataset(n_samples=args.samples)
        dataset_label = "physics_guided_synthetic_lushine"

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df[args.target].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=180, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42),
    }

    results = {}
    best_name, best_model, best_rmse = None, None, float("inf")

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, 100.0)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 4)}
        print(f"{name:20s} | MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model

    assert best_model is not None and best_name is not None
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "trained_on": dataset_label,
        "metrics": results,
    }
    OCEAN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OCEAN_MODEL_PATH)
    print(f"\nSaved best model ({best_name}) -> {OCEAN_MODEL_PATH}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "ocean_metrics.json").write_text(
        json.dumps({"trained_on": dataset_label, "best_model": best_name, "models": results}, indent=2),
        encoding="utf-8",
    )

    # Plot 1: Model comparison
    names = list(results.keys())
    rmses = [results[n]["RMSE"] for n in names]
    maes = [results[n]["MAE"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(names))
    w = 0.34
    ax.bar(x - w / 2, maes, width=w, label="MAE (lower is better)", color="#0ea5e9")
    ax.bar(x + w / 2, rmses, width=w, label="RMSE (lower is better)", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Error (Risk Points / 100)")
    ax.set_title("RipGuard AI — Oceanographic Risk Model Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "ocean_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Feature importances from best tree model
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        order = np.argsort(importances)
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.barh([FEATURE_NAMES[i] for i in order], importances[order], color="#14b8a6")
        ax.set_xlabel("Relative Importance")
        ax.set_title(f"Feature Importance — {best_name}")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "ocean_feature_importance.png", dpi=150)
        plt.close(fig)

    print(f"Saved report artifacts in {REPORTS_DIR}")


if __name__ == "__main__":
    main()
