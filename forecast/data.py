"""Intake-only feature contract. All timestamps are municipal local time."""

import numpy as np
import pandas as pd

H = np.array([24, 48, 72, 168])
GAP = pd.Timedelta(hours=int(H[-1]))


def read(path):
    names = ["תאריך פתיחה", "שעת פתיחה", "נושא", "נושא משנה", "תאריך סגירה"]
    d = pd.read_csv(path, usecols=names, low_memory=False)[names]
    d.columns = ["date", "time", "topic", "sub", "closed"]
    d["start"] = pd.to_datetime(d.date + " " + d.time, format="%d/%m/%Y %H:%M")
    d["end"] = pd.to_datetime(d.closed, format="%d/%m/%Y %H:%M")
    if d.start.isna().any() or (d.end < d.start).any() or d.topic.isna().any():
        raise ValueError("Missing intake data or negative duration")
    return (
        d[["start", "end", "topic", "sub"]]
        .sort_values("start", kind="stable")
        .reset_index(drop=True)
    )


def synthetic():
    rng = np.random.default_rng(42)
    start = pd.date_range("2024-01-01", "2025-03-01", freq="4h", inclusive="left")
    start = start[(start.hour == 0) | (rng.random(len(start)) > 0.22)]
    topic = rng.choice(["roads", "water"], len(start))
    hours = rng.exponential(np.where(topic == "water", 36, 110))
    end = (start + pd.to_timedelta(hours, unit="h")).to_series().reset_index(drop=True)
    end.iloc[::31] = pd.NaT
    return pd.DataFrame(
        dict(
            start=start,
            end=end,
            topic=topic,
            sub="other",
        )
    )


def join_events(d, events):
    return d.assign(day=d.start.dt.normalize()).merge(
        events, on="day", how="left", validate="many_to_one"
    )


def daily(d, topics, calendar, missing=()):
    if not calendar.equals(pd.date_range(calendar.min(), calendar.max())) or len(
        set(topics)
    ) != len(topics):
        raise ValueError("Expected continuous calendar and unique topics")
    days = d.start.dt.normalize()
    missing = pd.DatetimeIndex(missing)
    if (
        not days.isin(calendar).all()
        or not d.topic.isin(topics).all()
        or days.isin(missing).any()
        or not missing.isin(calendar).all()
    ):
        raise ValueError("Inconsistent coverage or unknown topic")
    counts = pd.crosstab(days, d.topic).reindex(
        index=calendar, columns=topics, fill_value=0
    )
    if len(missing):
        counts.loc[missing] = np.nan
    return counts


def closed_history(d):
    """Median of up to 30 prior observed durations by topic. Equal times excluded."""
    result = pd.Series(np.nan, index=d.index)
    for _, g in d.groupby("topic"):
        done = g.dropna(subset=["end"]).sort_values("end", kind="stable")
        hours = (done.end - done.start).dt.total_seconds() / 3600
        pos = done.end.searchsorted(g.start, side="left")
        result.loc[g.index] = np.r_[
            np.nan, hours.rolling(30, min_periods=1).median().values
        ][pos]
    return result


def split(d, start, stop):
    mature = d.start + GAP
    return d[mature < start], d[(d.start >= start) & (mature < stop)]


def labels(d, asof):
    if not (d.start + GAP < asof).all():
        raise ValueError("Incomplete follow-up")
    hours = (d.end.where(d.end < asof) - d.start).dt.total_seconds() / 3600
    return (hours.to_numpy()[:, None] <= H).astype(int)


def features(d):
    s = d.start
    return pd.DataFrame(
        dict(
            topic=d.topic.fillna("unknown"),
            sub=d["sub"].fillna("unknown"),
            weekday=s.dt.weekday.astype(str),
            minute=s.dt.hour * 60 + s.dt.minute,
        )
    )


def history(c):
    topics = c.columns

    def flat(frame):
        return frame.to_numpy().ravel()

    dates = c.index.repeat(len(topics))
    x = pd.DataFrame(
        dict(
            topic=np.tile(topics, len(c)),
            dow=dates.weekday,
            month=dates.month,
            dom=dates.day,
            weekend=(dates.weekday >= 4) & (dates.weekday <= 5),
        )
    )
    prior = c.shift(1)
    for n in (1, 3, 7, 14, 28, 56, 112):
        x[f"m{n}"] = flat(prior.rolling(n, min_periods=1).mean())
    x["week"] = flat(c.shift(7))
    x["sd"] = flat(prior.rolling(28, min_periods=2).std())
    for n in (4, 12):
        # Same weekday with a strict one-week lag.
        x[f"weekday{n}"] = flat(
            c.groupby(c.index.weekday).transform(
                lambda a: a.shift().rolling(n, min_periods=1).mean()
            )
        )
    x["total7"] = np.repeat(
        prior.sum(axis=1, min_count=1).rolling(7, min_periods=1).mean().values,
        len(topics),
    )
    return x
