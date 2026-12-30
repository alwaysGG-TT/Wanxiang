"""Recompute Q2 weather scenes, worst AutoLGBM window, and analysis figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "PVOD" / "station00.csv"
PRED = OUT / "test_comparison_forecasts.csv"
DEST = Path(__file__).resolve().parent
MODELS = ["SeasonalNaive", "AutoRidge", "AutoLGBM"]

raw = pd.read_csv(DATA, parse_dates=["date_time"])
raw = raw.rename(columns={"date_time": "ds"}).drop_duplicates("ds", keep="last")
pred = pd.read_csv(PRED, parse_dates=["ds", "origin"])
pred = pred[pred.model.isin(MODELS)].copy()

# A forecast window is its 96 test rows (h=96, 15-minute sampling). Define
# daytime as forecast timestamps 06:00 inclusive to 18:00 exclusive.
pred["hour"] = pred.ds.dt.hour + pred.ds.dt.minute / 60
joined = pred.merge(
    raw[["ds", "nwp_globalirrad", "lmd_totalirrad"]],
    on="ds",
    how="left",
    validate="many_to_one",
)
if joined.nwp_globalirrad.isna().any():
    raise ValueError("NWP join has missing values for test forecast timestamps")
window_weather = (
    joined[(joined.hour >= 6) & (joined.hour < 18)]
    .drop_duplicates(["origin", "ds"])
    .groupby("origin", as_index=False)
    .agg(
        nwp_globalirrad_day_std=("nwp_globalirrad", "std"),
        nwp_globalirrad_day_mean=("nwp_globalirrad", "mean"),
        lmd_totalirrad_day_mean=("lmd_totalirrad", "mean"),
        nwp_lmd_day_mae=(
            "nwp_globalirrad",
            lambda x: float(
                np.mean(
                    np.abs(
                        x.to_numpy()
                        - joined.loc[x.index, "lmd_totalirrad"].to_numpy()
                    )
                )
            ),
        ),
        n_day_points=("nwp_globalirrad", "count"),
    )
)
threshold = float(window_weather.nwp_globalirrad_day_std.quantile(0.5))
window_weather["scene"] = np.where(
    window_weather.nwp_globalirrad_day_std <= threshold,
    "稳定日",
    "高波动日",
)
window_weather["threshold_median_day_std"] = threshold
window_weather.to_csv(DEST / "window_scenes.csv", index=False)

joined = joined.merge(
    window_weather[["origin", "scene"]], on="origin", validate="many_to_one"
)
metrics = (
    joined.groupby(["scene", "model"], as_index=False)
    .agg(
        n_origins=("origin", "nunique"),
        n_predictions=("y", "size"),
        mae=("absolute_error", "mean"),
        rmse=("squared_error", lambda s: float(np.sqrt(s.mean()))),
    )
)
metrics.to_csv(DEST / "scene_metrics.csv", index=False)

window_model = (
    joined.groupby(["origin", "model"], as_index=False)
    .agg(
        mae=("absolute_error", "mean"),
        rmse=("squared_error", lambda s: float(np.sqrt(s.mean()))),
    )
)
auto_lgbm_windows = window_model[window_model.model == "AutoLGBM"].copy()
if auto_lgbm_windows.empty:
    raise ValueError("No AutoLGBM test windows found")
worst_origin = (
    auto_lgbm_windows.sort_values(["mae", "origin"], ascending=[False, True])
    .iloc[0]
    .origin
)
worst = joined[joined.origin == worst_origin].copy()
worst.to_csv(DEST / "worst_window_forecasts.csv", index=False)
worst_model = window_model[window_model.origin == worst_origin].merge(
    window_weather, on="origin", validate="many_to_one"
)
worst_model.to_csv(DEST / "worst_window_metrics.csv", index=False)

auto = joined[joined.model == "AutoLGBM"].sort_values("ds").copy()
auto_mae = float(auto.absolute_error.mean())
auto_rmse = float(np.sqrt(auto.squared_error.mean()))
auto_worst = worst[worst.model == "AutoLGBM"].sort_values("ds")
actual_peak = float(auto_worst.y.max())
pred_peak = float(auto_worst.y_pred.max())
actual_peak_ds = pd.Timestamp(auto_worst.loc[auto_worst.y.idxmax(), "ds"])
pred_peak_ds = pd.Timestamp(auto_worst.loc[auto_worst.y_pred.idxmax(), "ds"])
window_start = pd.Timestamp(auto_worst.ds.min())
window_end = pd.Timestamp(auto_worst.ds.max())
scene = str(worst.scene.iloc[0])
day = worst.drop_duplicates("ds").sort_values("ds")

# Overall test-period forecast effect.
fig, axes = plt.subplots(
    2,
    1,
    figsize=(16, 8),
    gridspec_kw={"height_ratios": [2, 1]},
    constrained_layout=True,
)
axes[0].plot(auto.ds, auto.y, color="black", ls="--", lw=1.2, label="Actual")
axes[0].plot(
    auto.ds,
    auto.y_pred,
    color="tab:blue",
    lw=1.0,
    label="AutoLGBM with NWP covariates",
)
axes[0].set_title(
    f"AutoLGBM test forecasts (32 windows, 3072 points): "
    f"MAE={auto_mae:.6f}, RMSE={auto_rmse:.6f}"
)
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Power")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.2)
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
axes[1].scatter(auto.y, auto.y_pred, s=8, alpha=0.35, color="tab:blue")
low = float(min(auto.y.min(), auto.y_pred.min()))
high = float(max(auto.y.max(), auto.y_pred.max()))
axes[1].plot([low, high], [low, high], color="black", ls="--", lw=1.0)
axes[1].set_title("Actual vs predicted")
axes[1].set_xlabel("Actual")
axes[1].set_ylabel("Predicted")
axes[1].grid(alpha=0.2)
fig.savefig(DEST / "autolgbm_overall_forecast.png", dpi=160)
plt.close(fig)


def save_scene_grid(scene_name, label, filename):
    origins = sorted(
        pd.to_datetime(window_weather.loc[window_weather.scene == scene_name, "origin"])
    )
    fig, axes = plt.subplots(
        4, 4, figsize=(18, 11), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, origin in zip(axes.flat, origins, strict=False):
        group = joined[
            (joined.model == "AutoLGBM") & (joined.origin == origin)
        ].sort_values("lead")
        ax.plot(group.lead, group.y, color="black", ls="--", lw=1.0, label="Actual")
        ax.plot(
            group.lead,
            group.y_pred,
            color="tab:blue",
            lw=1.3,
            label="Predicted",
        )
        ax.set_title(
            f"{pd.Timestamp(origin):%m-%d %H:%M}\n"
            f"MAE={group.absolute_error.mean():.3f} "
            f"RMSE={np.sqrt(group.squared_error.mean()):.3f}",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(origins) :]:
        ax.axis("off")
    for ax in axes.flat[: len(origins)]:
        ax.set_xlabel("Lead (15-min steps)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Power", fontsize=8)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"AutoLGBM - {label} group ({len(origins)} test windows)", fontsize=14)
    fig.savefig(DEST / filename, dpi=150)
    plt.close(fig)


save_scene_grid("稳定日", "stable", "autolgbm_stable_forecast.png")
save_scene_grid("高波动日", "high-volatility", "autolgbm_high_volatility_forecast.png")

# Worst AutoLGBM window: power curves and irradiance context.
fig, axes = plt.subplots(
    2,
    1,
    figsize=(15, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
    constrained_layout=True,
)
colors = {
    "SeasonalNaive": "tab:gray",
    "AutoRidge": "tab:orange",
    "AutoLGBM": "tab:blue",
}
for model in MODELS:
    group = worst[worst.model == model].sort_values("ds")
    axes[0].plot(
        group.ds,
        group.y_pred,
        label=model,
        lw=1.8 if model == "AutoLGBM" else 1.0,
        alpha=1.0 if model == "AutoLGBM" else 0.65,
        color=colors[model],
    )
axes[0].plot(
    auto_worst.ds,
    auto_worst.y,
    color="black",
    ls="--",
    lw=1.4,
    label="Actual",
)
axes[0].scatter([actual_peak_ds], [actual_peak], color="black", zorder=5)
axes[0].scatter([pred_peak_ds], [pred_peak], color="tab:blue", zorder=5)
worst_row = worst_model.loc[worst_model.model == "AutoLGBM"].iloc[0]
scene_label = (
    "stable weather group"
    if scene == "稳定日"
    else "high-volatility weather group"
)
axes[0].set_title(
    f"AutoLGBM worst-error window: origin {pd.Timestamp(worst_origin)} | "
    f"{scene_label}\n"
    f"{window_start} to {window_end}; AutoLGBM "
    f"MAE={worst_row['mae']:.6f}, RMSE={worst_row['rmse']:.6f}; "
    f"actual peak={actual_peak:.6f}, predicted peak={pred_peak:.6f}"
)
axes[0].set_ylabel("Power")
axes[0].legend(loc="upper left", ncol=4)
axes[0].grid(alpha=0.2)
axes[1].plot(
    day.ds,
    day.nwp_globalirrad,
    color="tab:blue",
    lw=1.2,
    label="NWP global irradiance",
)
axes[1].plot(
    day.ds,
    day.lmd_totalirrad,
    color="0.4",
    ls="--",
    lw=1.0,
    label="LMD total irradiance (reference only)",
)
axes[1].set_xlabel("Time")
axes[1].set_ylabel("Irradiance")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.2)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
fig.savefig(DEST / "autolgbm_worst_window.png", dpi=160)
plt.close(fig)

metadata = dict(
    models=MODELS,
    grouping_rule=(
        "per test window: std of nwp_globalirrad at forecast timestamps "
        "06:00 <= time < 18:00; median over all 32 test windows as threshold; "
        "<= threshold stable, > threshold high-volatility"
    ),
    threshold_median_day_std=threshold,
    scene_window_counts=window_weather.scene.value_counts().to_dict(),
    worst_window_selection_rule="origin with maximum AutoLGBM window MAE",
    worst_window=dict(
        origin=str(pd.Timestamp(worst_origin)),
        start=str(window_start),
        end=str(window_end),
        scene=scene,
        auto_lgbm_mae=float(worst_row["mae"]),
        auto_lgbm_rmse=float(worst_row["rmse"]),
        actual_peak=actual_peak,
        predicted_peak=pred_peak,
        actual_peak_time=str(actual_peak_ds),
        predicted_peak_time=str(pred_peak_ds),
        nwp_globalirrad_day_std=float(
            worst_model.loc[
                worst_model.model == "AutoLGBM", "nwp_globalirrad_day_std"
            ].iloc[0]
        ),
        nwp_globalirrad_day_mean=float(
            worst_model.loc[
                worst_model.model == "AutoLGBM", "nwp_globalirrad_day_mean"
            ].iloc[0]
        ),
        lmd_totalirrad_day_mean=float(
            worst_model.loc[
                worst_model.model == "AutoLGBM", "lmd_totalirrad_day_mean"
            ].iloc[0]
        ),
        nwp_lmd_day_mae=float(
            worst_model.loc[worst_model.model == "AutoLGBM", "nwp_lmd_day_mae"].iloc[0]
        ),
    ),
    auto_lgbm_overall=dict(mae=auto_mae, rmse=auto_rmse),
    sources=dict(
        raw=str(DATA),
        forecasts=str(PRED),
        scenes=str(DEST / "window_scenes.csv"),
        scene_metrics=str(DEST / "scene_metrics.csv"),
    ),
)
(DEST / "q2_analysis_metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(
    "Scene rule: daytime nwp_globalirrad std over 06:00<=time<18:00; "
    f"median threshold={threshold:.12g}; <= threshold stable, "
    "> threshold high-volatility"
)
print("Window counts:", window_weather.scene.value_counts().to_dict())
print("Scene metrics:")
print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print("Worst AutoLGBM window origin:", worst_origin)
print("Worst window NWP stats and per-model metrics:")
print(worst_model.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print("Worst window power range:")
print(
    worst.groupby("model")
    .agg(
        actual_min=("y", "min"),
        actual_max=("y", "max"),
        pred_min=("y_pred", "min"),
        pred_max=("y_pred", "max"),
    )
    .to_string(float_format=lambda x: f"{x:.6f}")
)
print("Saved figures:", sorted(p.name for p in DEST.glob("autolgbm_*.png")))
