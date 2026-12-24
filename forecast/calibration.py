import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize
from sklearn.isotonic import IsotonicRegression

METHODS = ("raw", "offset", "platt", "beta", "isotonic", "iso24")


def fit(method, y, p):
    if method not in METHODS:
        raise ValueError("Unknown calibration")
    if method == "iso24":
        return fit("isotonic", y[:, :1], p[:, :1])
    pars = []
    for target, a in zip(y.T, p.T):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        if method == "raw":
            v = []
        elif method == "offset":
            v = [brentq(lambda b: expit(logit(a) + b).mean() - target.mean(), -20, 20)]
        elif method == "isotonic":
            m = IsotonicRegression(out_of_bounds="clip").fit(a, target)
            v = [m.X_thresholds_.tolist(), m.y_thresholds_.tolist()]
        else:
            X = (
                np.column_stack([np.log(a), -np.log1p(-a), np.ones(len(a))])
                if method == "beta"
                else np.column_stack([logit(a), np.ones(len(a))])
            )

            def obj(w):
                z = X @ w
                return np.sum(np.logaddexp(0, z) - target * z), X.T @ (
                    expit(z) - target
                )

            res = minimize(
                obj,
                np.r_[np.ones(X.shape[1] - 1), 0],
                jac=True,
                bounds=[(0, None)] * (X.shape[1] - 1) + [(None, None)],
            )
            if not res.success:
                raise RuntimeError(res.message)
            v = res.x.tolist()
        pars.append(v)
    return pars


def apply(method, pars, p):
    if method not in METHODS:
        raise ValueError("Unknown calibration")
    if method == "iso24":
        out = p.copy()
        out[:, 0] = np.minimum(apply("isotonic", pars, p[:, :1])[:, 0], p[:, 1])
        return out
    if method == "raw":
        return p.copy()
    out = []
    for a, v in zip(p.T, pars):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        if method == "platt":
            z = expit(v[0] * logit(a) + v[1])
        if method == "beta":
            z = expit(v[0] * np.log(a) - v[1] * np.log1p(-a) + v[2])
        if method == "offset":
            z = expit(logit(a) + v[0])
        if method == "isotonic":
            z = np.interp(a, *v)
        out.append(z)
    return np.maximum.accumulate(np.column_stack(out), axis=1)
