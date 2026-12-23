from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset' / 'PVOD' / 'station00.csv'
PRED = OUT / 'test_comparison_forecasts.csv'
DEST = Path(__file__).resolve().parent

raw = pd.read_csv(DATA, parse_dates=['date_time'])
raw = raw.rename(columns={'date_time': 'ds'}).drop_duplicates('ds', keep='last')
pred = pd.read_csv(PRED, parse_dates=['ds', 'origin'])
models = ['SeasonalNaive', 'AutoRidge', 'AutoLGBM']
pred = pred[pred.model.isin(models)].copy()

# A forecast window is its 96 test rows (h=96, 15-minute sampling). Define
# daytime as forecast timestamps 06:00 inclusive to 18:00 exclusive.
pred['hour'] = pred.ds.dt.hour + pred.ds.dt.minute / 60
joined = pred.merge(raw[['ds', 'nwp_globalirrad', 'lmd_totalirrad']], on='ds', how='left', validate='many_to_one')
if joined.nwp_globalirrad.isna().any():
    raise ValueError('NWP join has missing values for test forecast timestamps')
window_weather = (joined[(joined.hour >= 6) & (joined.hour < 18)].drop_duplicates(['origin', 'ds'])
    .groupby('origin', as_index=False)
    .agg(nwp_globalirrad_day_std=('nwp_globalirrad', 'std'),
         nwp_globalirrad_day_mean=('nwp_globalirrad', 'mean'),
         lmd_totalirrad_day_mean=('lmd_totalirrad', 'mean'),
         nwp_lmd_day_mae=('nwp_globalirrad', lambda x: float(np.mean(np.abs(x.to_numpy() - joined.loc[x.index, 'lmd_totalirrad'].to_numpy())))),
         n_day_points=('nwp_globalirrad', 'count')))
threshold = float(window_weather.nwp_globalirrad_day_std.quantile(0.5))
window_weather['scene'] = np.where(window_weather.nwp_globalirrad_day_std <= threshold,
                                   '稳定日', '突变日')
window_weather['threshold_median_day_std'] = threshold
window_weather.to_csv(DEST / 'window_scenes.csv', index=False)

joined = joined.merge(window_weather[['origin', 'scene']], on='origin', validate='many_to_one')
metrics = (joined.groupby(['scene', 'model'], as_index=False)
    .agg(n_origins=('origin', 'nunique'), n_predictions=('y', 'size'),
         mae=('absolute_error', 'mean'),
         rmse=('squared_error', lambda s: float(np.sqrt(s.mean())))))
metrics.to_csv(DEST / 'scene_metrics.csv', index=False)
# Worst window is the origin with largest mean of the three model-specific MAEs.
window_model = (joined.groupby(['origin', 'model'], as_index=False)
    .agg(mae=('absolute_error', 'mean'), rmse=('squared_error', lambda s: float(np.sqrt(s.mean())))))
worst_origin = (window_model.groupby('origin').mae.mean().sort_values(ascending=False).index[0])
worst = joined[joined.origin == worst_origin].copy()
worst.to_csv(DEST / 'worst_window_forecasts.csv', index=False)
worst_model = window_model[window_model.origin == worst_origin].merge(
    window_weather, on='origin', validate='many_to_one')
worst_model.to_csv(DEST / 'worst_window_metrics.csv', index=False)
print('Columns:', list(raw.columns))
print('Sample:')
print(raw.head(3).to_string(index=False))
print(f'Scene rule: daytime nwp_globalirrad std over 06:00<=time<18:00; median threshold={threshold:.12g}; <= threshold stable, > threshold volatile')
print('Window counts:', window_weather.scene.value_counts().to_dict())
print('Scene metrics:')
print(metrics.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
print('Worst pooled-MAE origin:', worst_origin)
print('Worst window NWP stats and per-model metrics:')
print(worst_model.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
print('Worst window NWP vs measured irradiation:')
day = worst.drop_duplicates('ds')
print(day.agg(nwp_globalirrad_min=('nwp_globalirrad','min'), nwp_globalirrad_max=('nwp_globalirrad','max'), nwp_globalirrad_mean=('nwp_globalirrad','mean'), lmd_totalirrad_mean=('lmd_totalirrad','mean')).to_string())
print('Worst window power range:')
print(worst.groupby('model').agg(actual_min=('y','min'), actual_max=('y','max'), pred_min=('y_pred','min'), pred_max=('y_pred','max')).to_string(float_format=lambda x: f'{x:.6f}'))




