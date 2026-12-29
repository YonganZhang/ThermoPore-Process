"""PoreCavNet with directional moments, window messages and insertion features."""

import math

import torch
from torch import nn
from torch.nn import functional as F

# Loading a frozen network needs no training directories or data loaders.
import json
from pathlib import Path

C3, CH = "c3h6c3h8coremof", "ch4n2"
GASES = json.loads((Path(__file__).resolve().parents[1] / "configs/q3.json").read_text())["pressure_bar"]

PURE = ("full", "independent")
MODES = ("full", "no_dir", "no_graph", "direct", "no_heat")
R = 0.008314462618


def positive(raw):
    return F.softplus(raw) + 1.0e-7


def pure(a, b, h, p, delta_inv=0.0):
    # p has one broadcastable pressure vector per gas.
    b = b * torch.exp(h * delta_inv / R)
    z = b.unsqueeze(-1) * p
    q = (a.unsqueeze(-1) * (z / (1 + z))).sum(-2)
    w = (a * b).unsqueeze(-1) / (1 + z).square()
    heat = (w * h.unsqueeze(-1)).sum(-2) / w.sum(-2).clamp_min(1.0e-30)
    return q, heat


def binary(a, b, p, feed):
    # Shared site capacity, two affinities, fixed feed.
    z = (b * feed).unsqueeze(-1) * p
    return (a[:, None, :, None] * z / (1 + z.sum(1, keepdim=True))).sum(-2)


class PoreCavNet(nn.Module):
    def __init__(self, task, mode, nin, hidden=128):
        super().__init__()
        self.task = task
        self.mode = mode
        self.ispure = task in PURE
        self.register_buffer("mu", torch.zeros(nin))
        self.register_buffer("sd", torch.ones(nin))
        self.register_buffer("node_mu", torch.zeros(23))
        self.register_buffer("node_sd", torch.ones(23))
        self.register_buffer("dir", torch.ones(23))
        if mode == "no_dir":
            self.dir[[11, 12, 19, 20]] = 0
        self.node = nn.Sequential(nn.Linear(23, 32), nn.SiLU())
        self.message = nn.Sequential(nn.Linear(64, 32), nn.SiLU())
        self.global_in = nn.Linear(nin, hidden)
        self.read = nn.Linear(32, hidden, bias=False)
        self.body = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.07),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        nout = 72 if self.ispure else 18
        self.head = nn.Linear(hidden, nout)
        self.register_buffer("slope", torch.linspace(-2.0, 2.0, 6))
        if self.ispure:
            ps = []
            idx = []
            for i, row in enumerate(GASES.values()):
                idx.extend(i * 5 + j for j in range(len(row)))
                ps.append(row + [1.0] * (5 - len(row)))
            self.register_buffer("index", torch.tensor(idx))
            self.register_buffer("p", torch.tensor(ps)[None, :, None, :])
            self.register_buffer("scale", torch.tensor([1.0, 1.0, 1.0, 10.0])[None, :, None])
            self.register_buffer("base", torch.tensor([-0.7, -2.4, -3.4, -3.7])[None, :, None])
            self.register_buffer("href", torch.tensor([23.0, 15.0, 11.0, 5.0])[None, :, None])
        else:
            self.register_buffer("p", torch.tensor([1.0, 5.0, 10.0] if task == "mix" else [0.1, 1.0, 10.0]))
            self.register_buffer(
                "feed", torch.tensor([0.2, 0.8] if task == "mix" else [0.5, 0.5])[None, :, None]
            )
        self.register_buffer("target_mean", torch.zeros(28 if self.ispure else 3 if task == C3 else 6))
        self.register_buffer("target_std", torch.ones_like(self.target_mean))

    @torch.no_grad()
    def calibrate(self, x, n, y):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1.0e-5))
        a = n[n[:, :, 0] != 0]
        self.node_mu.copy_(a.mean(0))
        self.node_sd.copy_(a.std(0).clamp_min(1.0e-5))
        self.target_mean.copy_(y.nanmean(0))
        self.target_std.copy_(((y - self.target_mean).square().nanmean(0)).sqrt().clamp_min(1.0e-5))
        assert torch.isfinite(self.target_std + self.target_mean).all()

    def encode(self, x, n, e):
        g = self.global_in(((x - self.mu) / self.sd).clamp(-6, 6))
        mask = (n[:, :, 0:1] != 0).float()
        s = self.node(((n - self.node_mu) / self.node_sd).clamp(-6, 6) * self.dir) * mask
        c = self.message(torch.cat([s, e @ s], -1))
        c = self.read(((s + c) * mask).sum(1) / mask.sum(1).clamp_min(1))
        return self.body(g + (0.0 if self.mode == "no_graph" else 0.45) * c)

    def parameters_at(self, t, prior):
        if self.ispure:
            cap, logb, heat = t.reshape(-1, 4, 3, 6).unbind(2)
            return (
                positive(cap + 0.8) * self.scale,
                torch.exp((logb + self.base + self.slope).clamp(-15, 12)),
                self.href * positive(0.54 + 0.35 * heat),
            )
        cap, aff, contrast = t.reshape(-1, 3, 6).unbind(1)
        if self.task == C3:
            # The inserted gas supplies a Henry prior, corrected per site.
            a = positive(cap + 0.8)
            coeff = 0.35 * aff
            delta = 0.08 * contrast
            b = (prior[:, :, None] + math.log(1e5) + torch.stack([coeff + delta, coeff - delta], 1)).clamp(
                -20, 20
            ).exp() / a.sum(1)[:, None, None]
        else:
            a = positive(cap + (1.4 if self.task == CH else 2.0))
            logb = aff + self.slope + (-3.1 if self.task == CH else -2.6)
            share = (contrast + (1.3 if self.task == CH else 0.2)).sigmoid()
            b = logb.clamp(-16, 12).exp()[:, None, :] * torch.stack([share, 1 - share], 1) / self.feed
        return a, b

    def forward(self, x, n, e, prior, details=False):
        t = self.head(self.encode(x, n, e))
        if self.mode == "direct":
            if self.task == C3:
                base = torch.cat([prior[:, :1] - prior[:, 1:], prior], 1)
                return base + torch.cat([0.12 * t[:, :1], 0.35 * t[:, 1:3]], 1)
            return t[:, : len(self.target_mean)] * self.target_std + self.target_mean
        par = self.parameters_at(t, prior)
        if self.ispure:
            q, h = pure(*par, self.p)
            out = torch.cat([r.flatten(1).index_select(1, self.index) for r in (q, h)], 1)
        elif self.task == C3:
            a, b = par
            lk = (a[:, None] * b).sum(-1).log() - math.log(1e5)
            out = torch.cat([lk[:, :1] - lk[:, 1:], lk], 1)
        else:
            out = binary(*par, self.p, self.feed).flatten(1)
        return (out, par) if details else out

    def loss(self, z, y):
        ok = y.isfinite()
        y = y.nan_to_num()
        err = (z - y) / self.target_std

        def penalty(e):
            return F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.35, reduction="none") + 0.16 * e.square()

        loss = penalty(err)
        if self.task == C3:
            primary = penalty((z[:, 0].clamp(-6, 3).exp() - y[:, 0].exp()) / 0.35)
            return primary.mean() + 0.25 * loss[:, 0].mean() + 0.5 * (loss[:, 1:] * ok[:, 1:]).mean()
        if self.ispure:
            if self.mode == "no_heat":
                return loss[:, :14].mean()
            return loss[:, :14].mean() + 0.32 * (loss[:, 14:] * ok[:, 14:]).mean()
        return (loss * ok).mean()


def henry_rows(ids, folds, values):
    """q3metrics.targets uses benchmark fields 6, 4, 5 in order S_inf, K8, K6."""
    return [
        dict(sample_id=sample, fold=fold, selectivity=row[0], k_c3h8=row[1], k_c3h6=row[2])
        for sample, fold, row in zip(ids, folds, values, strict=True)
    ]
