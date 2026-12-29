"""Held-out 5-bar interpolation on raw records. This does not assess new structures."""

import numpy as np

from q3metrics import metrics


def mixture_pressure(q):
    q = q[np.isfinite(q).all((1, 2))]
    assert (q >= 0).all()
    # For a fixed feed a common-site model reduces to q_j=A_j*p/(1+B*p).
    # Optimize B by a 1-D projection of the two endpoints. A_j is nonnegative.
    x = q[:, :, 0]
    y = q[:, :, 2]
    xx = (x * x).sum(1)
    yy = (y * y).sum(1)
    xy = (x * y).sum(1)
    # Principal positive eigenvector (1,r) of the endpoint Gram matrix, clipped
    # to 1<=r<=10, the range of q(10)/q(1) including both limiting cases.
    r = np.where(yy > xx, 10.0, 1.0)
    ok = xy > 0
    r[ok] = (yy[ok] - xx[ok] + np.hypot(yy[ok] - xx[ok], 2 * xy[ok])) / (2 * xy[ok])
    hi = int((r >= 10).sum())
    lo = int((r <= 1).sum())
    r = np.clip(r, 1, 10)[:, None]
    a = (x + y * r) / (1 + r * r)
    pred = a * (9 * r / (8 + r))
    assert np.all(pred >= a - 1e-10) and np.all(pred <= a * r + 1e-10)
    return {
        "n": len(q),
        "zero_endpoints": int(((xx + yy) == 0).sum()),
        "saturation_boundary": lo,
        "henry_boundary": hi,
        "component_5bar": {name: metrics(q[:, j, 1], pred[:, j]) for j, name in enumerate(["Xe", "Kr"])},
        "total_5bar": metrics(q[:, :, 1].sum(1), pred.sum(1)),
    }
