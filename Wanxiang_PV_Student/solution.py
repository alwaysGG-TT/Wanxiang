"""Course interface: train-only daily Ridge experts with a NWP stability gate."""
import numpy as np
import pandas as pd

SEED = 2025
WINDOWS = (3, 7)
ALPHA = 2.0


def _day_std(forecast):
    t = pd.to_datetime(forecast['time'])
    daytime = (t.dt.hour >= 6) & (t.dt.hour < 18)
    ghi = forecast['nwp_ghi'].to_numpy(dtype=float)[daytime.to_numpy()]
    return float(np.std(ghi)) if len(ghi) else 0.0


def _features(history, forecast, days):
    p = history['power_mw'].to_numpy(dtype=float)
    cap = float(forecast['capacity_mw'].iloc[0])
    # The preceding complete day and trailing window mean are known at issue time.
    prev = p[-96:] / cap
    trail = p[-days * 96:].reshape(days, 96).mean(axis=0) / cap
    ghi = forecast['nwp_ghi'].to_numpy(dtype=float) / 1000.0
    temp = forecast['nwp_temp'].to_numpy(dtype=float) / 40.0
    t = pd.to_datetime(forecast['time'])
    minute = t.dt.hour.to_numpy() * 60 + t.dt.minute.to_numpy()
    phase = 2 * np.pi * minute / 1440.0
    # Slot-wise time features, plus a constant intercept.
    return np.concatenate([prev, trail, ghi, temp, np.sin(phase), np.cos(phase), [1.0]])


def _daily_examples(train, site, days):
    d = train[train.site == site].copy()
    d['time'] = pd.to_datetime(d['time'])
    d = d.sort_values('time')
    dates = sorted(d.time.dt.normalize().unique())
    by_date = {pd.Timestamp(day): g for day, g in d.groupby(d.time.dt.normalize())}
    X, Y, variability = [], [], []
    for i in range(days, len(dates)):
        hist_days = dates[i-days:i]
        target_day = pd.Timestamp(dates[i])
        if any(len(by_date[pd.Timestamp(day)]) != 96 for day in hist_days):
            continue
        h = pd.concat([by_date[pd.Timestamp(day)] for day in hist_days], ignore_index=True)
        f = by_date[target_day]
        if len(f) != 96 or not f.time.dt.hour.to_list()[0] == 0:
            continue
        X.append(_features(h, f, days))
        Y.append(f.power_mw.to_numpy(dtype=float) / float(f.capacity_mw.iloc[0]))
        variability.append(_day_std(f))
    return np.asarray(X), np.asarray(Y), np.asarray(variability)


def _fit_window(train, days):
    models = {}
    thresholds = {}
    for site in sorted(train.site.unique()):
        X, Y, variability = _daily_examples(train, site, days)
        if len(X) == 0:
            raise ValueError(f'Not enough complete training days for site {site}')
        # Ridge with unpenalized intercept; all feature columns remain in native scales.
        penalty = np.eye(X.shape[1]) * ALPHA
        penalty[-1, -1] = 0.0
        models[site] = np.linalg.solve(X.T @ X + penalty, X.T @ Y)
        thresholds[site] = float(np.median(variability))
    return {'coef': models, 'threshold': thresholds, 'days': days}


def fit(train):
    """Fit both fixed-window experts from the supplied training period only."""
    return {days: _fit_window(train.copy(), days) for days in WINDOWS}


def predict_fixed(models, history, forecast, days):
    site = forecast.site.iloc[0]
    x = _features(history, forecast, days)
    normalized = x @ models[days]['coef'][site]
    capacity = forecast.capacity_mw.to_numpy(dtype=float)
    return np.clip(normalized, 0.0, 1.0) * capacity


def predict(models, history, forecast):
    """Choose 3d for stable NWP, 7d for high-variability NWP; return 96 MW values."""
    site = forecast.site.iloc[0]
    days = 7 if _day_std(forecast) > models[7]['threshold'][site] else 3
    return predict_fixed(models, history, forecast, days)
