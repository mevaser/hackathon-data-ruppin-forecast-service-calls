"""Local sensitivity analysis. Change the timestamp, never encoded coordinates."""

import pandas as pd
from .data import features, H
from .model import predict


def alternatives(models, row, offset_days=(0, 1, 2, 3, 4, 5, 6)):
    if (
        not len(offset_days)
        or offset_days[0] != 0
        or any(type(n) is not int or n < 0 for n in offset_days)
    ):
        raise ValueError("Use nonnegative whole days beginning at zero")
    cases = pd.DataFrame(
        {
            "start": [row.start + pd.Timedelta(days=n) for n in offset_days],
            "topic": row.topic,
            "sub": row["sub"],
        }
    )
    probabilities = predict(models, features(cases))
    for h, p in zip(H, probabilities.T):
        cases[f"p{h}"] = p
        cases[f"delta{h}"] = p - p[0]
    return cases
