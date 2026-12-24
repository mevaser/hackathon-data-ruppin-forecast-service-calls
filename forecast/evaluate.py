"""Forward-only evaluation. Keep final scores out of model selection."""

import numpy as np
import pandas as pd
from .data import daily, features, labels, split, GAP
from .model import train, predict, volume
from .calibration import METHODS, fit, apply


CUT = pd.Timestamp("2025-01-01")
STOP = pd.Timestamp("2025-03-01")


def score(y, p):
    return ((p - y) ** 2).mean(axis=0).tolist()


def select(past, iterations):
    errors = {k: [] for k in METHODS}
    history = []
    dates = pd.date_range("2024-05-01", CUT, freq="2MS")
    for start, end in zip(dates, dates[1:]):
        # Keep the last week for later calibration only when its labels mature.
        sample = past[
            (past.start >= start) & (past.start < end) & (past.start + GAP < CUT)
        ]
        models = train(past, start, iterations)
        p = predict(models, features(sample))
        if history:
            old = pd.concat(history)
            old = old[old.start + GAP < start]
            mask = (sample.start + GAP < end).values
            y = labels(sample[mask], end)
            for k in METHODS:
                params = fit(k, labels(old, start), np.stack(old.prob))
                errors[k].append(score(y, apply(k, params, p[mask])))
        history.append(sample.assign(prob=list(p)))
    validation = {k: float(np.mean(v)) for k, v in errors.items()}
    chosen = min(validation, key=validation.get)
    old = pd.concat(history)
    frozen = {k: fit(k, labels(old, CUT), np.stack(old.prob)) for k in METHODS}
    return validation, chosen, frozen


def evaluate(d, iterations=180, missing=(), topics=None):
    calendar = pd.date_range("2024-01-01", STOP, inclusive="left")
    d = d[(d.start >= calendar[0]) & (d.start < STOP)].copy()
    past = d[d.start < CUT].copy()
    past.loc[past.end >= CUT, "end"] = pd.NaT
    if topics is None:
        topics = sorted(past.topic.unique())
    validation, chosen, frozen = select(past, iterations)
    models = train(past, CUT, iterations)
    _, v = split(d, CUT, STOP)
    y = labels(v, STOP)
    raw = predict(models, features(v))
    known = v.end.notna().values
    scores = {k: score(y, apply(k, pars, raw)) for k, pars in frozen.items()}
    scores.update(
        n=len(v),
        missing=int((~known).sum()),
        raw_timestamped=score(y[known], raw[known]) if known.any() else None,
    )
    c = daily(d, topics, calendar, missing)
    return dict(
        validation=validation,
        selected=chosen,
        closure=scores,
        volume=volume(c, CUT, 260 if iterations == 180 else iterations),
    )
