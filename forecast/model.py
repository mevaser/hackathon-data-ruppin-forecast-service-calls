import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from .data import features, labels, GAP, history


def train(d, asof, iterations=180):
    past = d[d.start + GAP < asof]
    x = features(past)
    models = []
    for y in labels(past, asof).T:
        if len(np.unique(y)) != 2:
            raise ValueError("Need positive and negative examples per horizon")
        model = CatBoostClassifier(
            iterations=iterations,
            depth=5,
            learning_rate=0.06,
            random_seed=42,
            cat_features=["topic", "sub", "weekday"],
            one_hot_max_size=255,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        models.append(model.fit(x, y))
    return models


def predict(models, x):
    if len(models) != 4 or any(list(x) != m.feature_names_ for m in models):
        raise ValueError("Model schema mismatch")
    raw = np.column_stack([m.predict_proba(x, thread_count=2)[:, 1] for m in models])
    return np.maximum.accumulate(raw, axis=1)


def volume(c, cut, iterations=260):
    """Next-day predictions, refreshing features after each observed day."""
    x = history(c)
    dates = c.index.repeat(len(c.columns))
    y = c.to_numpy().ravel()
    past = (dates < cut) & (dates >= "2024-02-01") & np.isfinite(y)
    test = (dates >= cut) & np.isfinite(y)
    if not test.any():
        raise ValueError("No covered test dates")
    model = CatBoostRegressor(
        iterations=iterations,
        depth=6,
        learning_rate=0.065,
        loss_function="Poisson",
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        cat_features=["topic"],
        one_hot_max_size=200,
    )
    model.fit(x.loc[past], y[past])
    q = x.loc[test]
    preds = {
        "weekday12": q.weekday12.fillna(0).values,
        "last_week": q.week.fillna(0).values,
        "mean28": q.m28.fillna(0).values,
        "poisson": model.predict(q, prediction_type="Exponent"),
    }
    actual = y[test].reshape(-1, len(c.columns)).sum(axis=1)
    scores = {"days": len(actual)}
    for name, p in preds.items():
        diff = p.reshape(-1, len(c.columns)).sum(axis=1) - actual
        peak = actual >= np.quantile(actual, 0.9)
        scores[name] = dict(
            mae=float(np.abs(diff).mean()),
            peak_shortfall=float(np.maximum(-diff[peak], 0).mean()),
        )
    return scores
