"""Check local equivariance, readout invariance and sample isolation on permitted graphs."""

import json
import pickle

import numpy as np
import torch

from arch_net import R, pure
from arch_unified import Unified
from arch_unified_cache import CACHE, ROOT, sha
from arch_unified_data import Flat


def test_thermo_derivatives():
    """Verify the heat by differentiating q at constant loading, independent of heat weights."""
    torch.manual_seed(17)
    net = Unified(171).eval()
    a, b, h = [t.double().detach() for t in net.parameters_at(torch.randn(9, 36))]
    for pressure in (0.01, 0.09, 0.5, 0.9, 2.5, 100):
        log_p = torch.full((9, 2, 1, 1), np.log(pressure), dtype=torch.double, requires_grad=True)
        inv_t = torch.zeros((9, 2, 1), dtype=torch.double, requires_grad=True)
        q, heat = pure(a, b, h, log_p.exp(), inv_t)
        d_qp, d_qt = torch.autograd.grad(q.sum(), (log_p, inv_t))
        assert (d_qp > 0).all() and (d_qt > 0).all()
        assert (q.squeeze(-1) < a.sum(-1)).all()
        torch.testing.assert_close(heat, R * d_qt / d_qp.squeeze(-1), rtol=1e-9, atol=1e-10)
    print("passed thermodynamic derivatives and finite capacities")


def test_graph():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    info = json.loads((ROOT / "full.json").read_bytes())["shards"]
    records = []
    for f in info:
        buf = (CACHE / f["file"]).read_bytes()
        assert sha(buf) == f["sha256"]
        records.extend(list(pickle.loads(buf).values())[:3])
        if len(records) >= 3:
            break
    g = Flat(records, "cpu")
    idx = np.arange(3)
    graph = g.batch(idx)
    net = Unified(171).eval()
    x = torch.randn(3, 171)
    n = torch.randn(3, 12, 23)
    e = torch.eye(12).expand(3, -1, -1)

    def run(graph):
        return net(x, n, e, graph)

    ref = run(graph)
    assert (ref > 0).all()
    torch.testing.assert_close(ref[1:2], net(x[1:2], n[1:2], e[1:2], g.batch(idx[1:2])), atol=1e-5, rtol=1e-5)
    for sign in (1.0, -1.0):
        q = torch.linalg.qr(torch.randn(3, 3)).Q
        q[:, 2] *= sign
        trans = list(graph)
        for j in (2, 4):
            trans[j] = graph[j] @ q
        torch.testing.assert_close(ref, run(trans), atol=1e-5, rtol=1e-5)
        z, nbr, v, *_ = graph
        _, unit, rad = net.chemistry.radial(v, nbr >= 0)
        h = net.chemistry.embedding(z)
        start = torch.zeros(len(h), 3, 16)
        layer = net.chemistry.layers[0]
        s, v0 = layer(h, start, nbr.clamp_min(0), rad, unit)
        t, v1 = layer(h, start, nbr.clamp_min(0), rad, unit @ q)
        torch.testing.assert_close(s, t, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q.T @ v0, v1, atol=1e-5, rtol=1e-5)
    target = torch.rand_like(ref)
    target[:, 13] = torch.nan
    loss = net.objective(ref, target, torch.ones(14))
    loss.backward()
    for part in (
        net.chemistry.embedding,
        net.chemistry.layers[0].propagate,
        net.chemistry.bridge,
        net.global_in,
        net.node,
        net.head,
    ):
        norm = sum(p.grad.abs().sum().item() for p in part.parameters())
        assert np.isfinite(norm) and norm > 0
    print("passed E(3), isolation and gradients", sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    test_thermo_derivatives()
    test_graph()
