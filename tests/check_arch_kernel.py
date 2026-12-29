"""Numerical checks against an independent, scalar numpy pair sum."""

import ctypes as ct

import numpy as np
import torch

from arch_data import OUT, gpu
from arch_lj import compute, expand, samples


def main():
    gpu()
    fn = ct.CDLL(str(OUT / "cache/lj.so")).insertion
    cell = np.array([[9, 0, 0], [2, 13, 0], [1.7, -0.2, 11]], dtype="f")
    atoms = np.array([[0.01, 0.8, 0.5, 52.84, 3.43], [0.8, 0.7, 0.9, 30.19, 3.12]], dtype="f")
    raw = samples(8)
    t = torch.tensor(raw, device="cuda")
    shifts = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    points = ((atoms[None, :, :3] + shifts[:, None, :]) @ cell).reshape(-1, 3)

    def pair(x, sig, eps):
        dist = np.linalg.norm(x[:, None] - points[None], axis=2)
        e, s = np.tile(atoms[:, 3:], (len(shifts), 1)).T
        ratio = ((sig + s) * 0.5 / np.maximum(dist, np.sqrt(3.0))) ** 6
        return (4 * np.sqrt(e * eps) * (ratio**2 - ratio) * (dist < 12)).sum(1)

    for c3 in [False, True]:
        xyz = expand(atoms, cell, 13.55 if c3 else 12.0)
        val = compute(fn, xyz, np.array([0, len(xyz)], "i"), cell[None], t, c3)[0].cpu().numpy()
        p = raw[:, :3].astype(float) @ cell
        u = raw[:, 3:6]
        v = raw[:, 6:9]
        if c3:
            h = pair(p + 1.54 * u, 3.75, 98)
            a = pair(p, 3.95, 46)
            b = pair(p, 3.77, 46)
            c = p - 0.627 * u + 1.407 * v
            d = p - 0.664 * u + 1.164 * v
            want = [
                h + a + pair(c, 3.75, 98),
                h + b + pair(d, 3.72, 85),
                h + b + pair(c, 3.72, 85),
                h + a + pair(d, 3.75, 98),
            ]
        else:
            want = [
                pair(p, s, e)
                for s, e in [(3.73, 148), (3.31, 80), (2.96, 36.7), (4.1, 220), (3.55, 120), (3.95, 180)]
            ]
        np.testing.assert_allclose(val, want, atol=0.01, rtol=3.0e-5)
        print(c3, val.shape, "ok")


if __name__ == "__main__":
    main()
