"""The eight original MLForecast Auto models, sharing frozen prediction."""

from ..native_automl import AutoMLForecastWindowAdapter

ML_MODELS = {
    "AutoLinearRegression": "AutoLinearRegression",
    "AutoRidge": "AutoRidge",
    "AutoLasso": "AutoLasso",
    "AutoElasticNet": "AutoElasticNet",
    "AutoRandomForest": "AutoRandomForest",
    "AutoLGBM": "AutoLightGBM",
    "AutoXGBoost": "AutoXGBoost",
    "AutoCatboost": "AutoCatboost",
}


def create_ml_model(
    name, *, season_length, alias=None, future_covariate_cols=(), **kwargs
):
    """Keep native AutoML search spaces; AutoLGBM can consume future covariates."""
    import mlforecast.auto as auto

    if name not in ML_MODELS:
        raise ValueError(f"Unknown ML model {name}")
    future_covariate_cols = tuple(future_covariate_cols)
    if name == "AutoLGBM" and future_covariate_cols:
        from ..native_automl import AutoLGBMFutureCovariateAdapter

        return AutoLGBMFutureCovariateAdapter(
            getattr(auto, ML_MODELS[name])(),
            alias=alias or name,
            season_length=season_length,
            future_covariate_cols=future_covariate_cols,
            **kwargs,
        )
    if future_covariate_cols:
        raise ValueError(f"{name} cannot consume future covariates")
    return AutoMLForecastWindowAdapter(
        getattr(auto, ML_MODELS[name])(),
        alias=alias or name,
        season_length=season_length,
        **kwargs,
    )
