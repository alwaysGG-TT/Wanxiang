"""Merge the corrected AutoLGBM rerun into the existing Q2 three-model outputs.

SeasonalNaive and AutoRidge predictions/scores are kept from the original run.
Only AutoLGBM rows are replaced. Validation ranking, inverse-MAE ensemble
weights, test ensembles, and the combined test-windows plot are then recomputed
from the preserved member predictions.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs" / "pvod_models_autolgbm_rerun"
DATA = ROOT / "dataset" / "PVOD" / "station00.csv"
ENSEMBLES = ("MedianEnsemble", "WeightedEnsemble")

sys.path.insert(0, str(ROOT / "examples"))
from pvod_split_pipeline import load_station  # noqa: E402

from eneygyexpert.data import ForecastData  # noqa: E402
from eneygyexpert.rolling_models.plotting import plot_test_windows  # noqa: E402
from eneygyexpert.rolling_models.prediction_ensemble import (  # noqa: E402
    ensemble_test_results,
)


def replace_model_row(base, replacement, model):
    """Replace exactly one model row while preserving row order."""
    rows = replacement.loc[replacement.model == model]
    positions = base.index[base.model == model]
    if len(rows) != 1 or len(positions) != 1:
        raise ValueError(f"Expected exactly one {model} row in both frames")
    position = positions[0]
    return pd.concat(
        [
            base.iloc[:position],
            rows[base.columns],
            base.iloc[position + 1 :],
        ],
        ignore_index=True,
    )


def load_q2_data():
    frame = load_station(str(DATA))
    frame["unique_id"] = "PVOD"
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))
    return ForecastData(
        frame,
        freq="15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )


def main():
    old_selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    new_selection = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    if old_selection["boundaries"] != new_selection["boundaries"]:
        raise ValueError("Rerun split boundaries differ from the preserved Q2 run")
    if old_selection["inner_n_windows"] != new_selection["inner_n_windows"]:
        raise ValueError("Rerun inner window count differs from the preserved Q2 run")

    old_val_scores = pd.read_csv(OUT / "validation_scores.csv")
    new_val_scores = pd.read_csv(RAW / "validation_scores.csv")
    merged_val_scores = replace_model_row(
        old_val_scores, new_val_scores, "AutoLGBM"
    )
    merged_val_scores.to_csv(OUT / "validation_scores.csv", index=False)
    shutil.copyfile(RAW / "validation_AutoLGBM.csv", OUT / "validation_AutoLGBM.csv")

    old_test = pd.read_csv(
        OUT / "test_comparison_forecasts.csv", parse_dates=["ds", "origin"]
    )
    new_test = pd.read_csv(
        RAW / "test_comparison_forecasts.csv", parse_dates=["ds", "origin"]
    )
    keys = ["unique_id", "origin", "ds", "lead", "y"]
    old_lgbm = old_test.loc[old_test.model == "AutoLGBM"].sort_values(
        keys
    ).reset_index(drop=True)
    new_lgbm = new_test.loc[new_test.model == "AutoLGBM"].sort_values(
        keys
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(old_lgbm[keys], new_lgbm[keys])

    old_single_order = [
        m for m in old_test.model.drop_duplicates() if m not in ENSEMBLES
    ]
    if set(old_single_order) != {"SeasonalNaive", "AutoRidge", "AutoLGBM"}:
        raise ValueError(f"Unexpected single-model set: {old_single_order}")
    single_frames = {
        m: (
            new_test.loc[new_test.model == m].copy()
            if m == "AutoLGBM"
            else old_test.loc[old_test.model == m].copy()
        )
        for m in old_single_order
    }

    selected_models = (
        merged_val_scores.sort_values(["mae", "model"])
        .head(3)
        .model.astype(str)
        .tolist()
    )
    selected_model = selected_models[0]
    validation = {
        m: SimpleNamespace(
            summary=pd.DataFrame(
                [merged_val_scores.loc[merged_val_scores.model == m].iloc[0]]
            )
        )
        for m in selected_models
    }
    results = {
        m: SimpleNamespace(forecasts=single_frames[m].copy()) for m in selected_models
    }
    data = load_q2_data()
    ensembles, weights = ensemble_test_results(
        data, results, validation, seasonality=96
    )

    frames = [single_frames[m] for m in old_single_order]
    frames.extend(ensembles[m].forecasts for m in ENSEMBLES)
    merged_test = pd.concat(frames, ignore_index=True)[old_test.columns]
    merged_test.to_csv(OUT / "test_comparison_forecasts.csv", index=False)

    old_test_scores = pd.read_csv(OUT / "test_comparison_scores.csv")
    new_test_scores = pd.read_csv(RAW / "test_comparison_scores.csv")
    merged_test_scores = replace_model_row(
        old_test_scores, new_test_scores, "AutoLGBM"
    )
    merged_test_scores = merged_test_scores.loc[
        ~merged_test_scores.model.isin(ENSEMBLES)
    ]
    merged_test_scores = pd.concat(
        [
            merged_test_scores,
            *(ensembles[m].summary for m in ENSEMBLES),
        ],
        ignore_index=True,
    )[old_test_scores.columns]
    merged_test_scores.to_csv(OUT / "test_comparison_scores.csv", index=False)

    old_winner = old_selection["selected_model"]
    merged_selection = dict(old_selection)
    merged_selection["models"] = dict(old_selection["models"])
    merged_selection["models"]["AutoLGBM"] = new_selection["models"]["AutoLGBM"]
    merged_selection["tuning_logs"] = dict(old_selection["tuning_logs"])
    merged_selection["tuning_logs"]["AutoLGBM"] = new_selection["tuning_logs"][
        "AutoLGBM"
    ]
    merged_selection["selected_model"] = selected_model
    merged_selection["selected_models"] = selected_models
    merged_selection["ensemble_weights"] = weights
    (OUT / "selection.json").write_text(
        json.dumps(merged_selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if selected_model != old_winner:
        for name in ("test_forecasts.csv", "test_scores.csv", "test_by_lead.csv"):
            shutil.copyfile(RAW / name, OUT / name)
    if (RAW / "model_catalog.csv").exists():
        shutil.copyfile(RAW / "model_catalog.csv", OUT / "model_catalog.csv")

    test_results = {
        m: SimpleNamespace(
            forecasts=(
                single_frames[m]
                if m in single_frames
                else ensembles[m].forecasts
            )
        )
        for m in [*old_single_order, *ENSEMBLES]
    }
    path = plot_test_windows(
        data,
        test_results,
        OUT,
        n_windows=5,
        seed=42,
        context_length=672,
    )
    summary = dict(
        old_selected_model=old_winner,
        selected_model=selected_model,
        selected_models=selected_models,
        ensemble_weights=weights,
        auto_lgbm_validation=merged_val_scores.loc[
            merged_val_scores.model == "AutoLGBM"
        ].to_dict("records")[0],
        auto_lgbm_test=merged_test_scores.loc[
            merged_test_scores.model == "AutoLGBM"
        ].to_dict("records")[0],
        boundaries=merged_selection["boundaries"],
        inner_n_windows=merged_selection["inner_n_windows"],
        auto_lgbm_capabilities=merged_selection["models"]["AutoLGBM"][
            "capabilities"
        ],
        combined_plot=str(path),
    )
    (OUT / "q2_analysis" / "autolgbm_rerun_merge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
