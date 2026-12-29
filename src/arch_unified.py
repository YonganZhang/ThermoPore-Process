"""E(3) atom messages, vector projections to cavities and periodic insertion moments."""

import torch
from torch import nn
from torch.nn import functional as F

from arch_net import PoreCavNet, positive, pure


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def pool(t, owner, counts):
    sums = t.new_zeros(len(counts), t.shape[-1], dtype=torch.float32)
    return sums.index_add_(0, owner, t.float()) / counts[:, None]


class Interaction(nn.Module):
    """Edge scalars gate equivariant vector messages. Only contractions update scalar features."""

    def __init__(self):
        super().__init__()
        self.src = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 48))
        self.filter = mlp(16, 32, 48)
        self.mix = mlp(64 + 32 + 16 + 16, 160, 80)
        self.propagate = nn.Linear(16, 16, bias=False)

    def forward(self, x, v, nbr, rad, unit):
        messages = self.src(x)[nbr] * self.filter(rad) * (rad.sum(-1, keepdim=True) > 0)
        s, a = messages.split((32, 16), dim=-1)
        dv = torch.bmm(unit.transpose(1, 2), a.float()) * 0.5
        u = v + self.propagate(dv).float()
        invariant = torch.cat((u.norm(dim=1), (dv * v).sum(1)), 1)
        update = self.mix(torch.cat((x, s.sum(1) * 0.25, invariant), 1))
        return x + update[:, :64], u * torch.sigmoid(update[:, None, 64:])


class Chemistry(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(119, 64)
        # Coordinates near a metal and the coordination number of its oxygen ligands matter
        # even for elements with little supervised support. Share a metal representation.
        kind = torch.zeros(119, 8)
        kind[:, 0] = 1
        for i, z in enumerate([1, 6, 7, 8, 9, 17, 35], 1):
            kind[z, 0] = 0
            kind[z, i] = 1
        kind[[2, 5, 10, 14, 15, 16, 18, 33, 34, 36, 53, 54], 0] = 0
        self.register_buffer("kind", kind)
        self.register_buffer(
            "centers",
            torch.tensor(
                [0.9, 1.1, 1.25, 1.4, 1.55, 1.75, 1.95, 2.15, 2.4, 2.7, 3.0, 3.4, 3.8, 4.3, 4.9, 5.5]
            ),
        )
        self.register_buffer(
            "width",
            torch.tensor(
                [0.18, 0.15, 0.15, 0.14, 0.17, 0.19, 0.2, 0.23, 0.26, 0.3, 0.33, 0.36, 0.4, 0.44, 0.48, 0.56]
            ),
        )
        self.initial = nn.Linear(8 + 8 + 2, 64)
        self.layers = nn.ModuleList(Interaction() for _ in range(3))
        self.bridge = mlp(64 + 16 + 16, 96, 64)
        self.cavity = mlp(5, 64, 64)
        self.node = nn.Sequential(nn.LayerNorm(64), mlp(64, 128, 96))
        self.wall = nn.Sequential(nn.LayerNorm(64), mlp(64, 128, 96))
        self.fuse = nn.Sequential(nn.Linear(192, 256), nn.SiLU(), nn.Linear(256, 128))

    def radial(self, v, live):
        d = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        unit = v / d
        rbf = torch.exp(-((d - self.centers) / self.width).square())
        return d, unit, rbf * live[..., None]

    def forward(self, graph):
        z, nbr, vec, cid, u, c, atom_id, void_id, na, nc = graph
        valid = nbr >= 0
        nbr = nbr.clamp_min(0)
        d, unit, rad = self.radial(vec, valid)
        species = self.kind[z]
        cutoff = (
            1.74
            + 0.61 * species[:, 0:1]
            + 0.43 * species[nbr, 0]
            - 0.34 * (species[:, 1:2] + species[nbr, 1])
        )
        contact = torch.sigmoid((cutoff - d.squeeze(-1)) / 0.09) * valid
        ligand = (species[nbr] * contact[:, :, None]).sum(1)
        open_dir = (unit * contact[:, :, None]).sum(1).norm(dim=-1, keepdim=True)
        x = 0.35 * self.embedding(z) + self.initial(
            torch.cat((species, ligand, contact.sum(1, keepdim=True), open_dir), 1)
        )
        v = vec.new_zeros(len(z), 3, 16)
        for step in self.layers:
            x, v = step(x, v, nbr, rad, unit)
        # Contraction with the actual atom-to-cavity ray, invariant also under inversion.
        _, ray, rbf = self.radial(u, cid >= 0)
        projected = (v[cid] * ray[..., None]).sum(2)
        env = self.bridge(torch.cat((x[cid], projected, rbf), -1)).mean(1)
        static = c * c.new_tensor([0.4, 0.25, 0.15, 0.1, 5.0])
        a = pool(self.node(x), atom_id, na)
        b = pool(self.wall(env + self.cavity(static)), void_id, nc)
        return self.fuse(torch.cat((a, b), 1)).float()


class Unified(PoreCavNet):
    """Shared chemistry embedding, cavity/window summary, insertion moments and six-site equilibrium."""

    def __init__(self, nin):
        super().__init__("independent", "full", nin)
        self.chemistry = Chemistry()
        self.fusion = nn.Sequential(nn.Linear(256, 192), nn.SiLU(), nn.Dropout(0.06), nn.Linear(192, 128))
        self.head = nn.Linear(128, 2 * 3 * 6)
        self.register_buffer("q_index", torch.tensor([0, 1, 2, 3, 4, 5, 6]))
        self.register_buffer("ref_heat", torch.tensor([23.0, 12.0])[None, :, None])
        self.register_buffer("ref_logb", torch.tensor([-1.4, -3.95])[None, :, None])
        self.register_buffer(
            "q_pressure",
            torch.tensor([[0.01, 0.05, 0.1, 0.5, 2.5], [0.09, 0.9, 0.9, 0.9, 0.9]])[None, :, None, :],
        )

    def features(self, x, n, e, graph):
        chem = self.chemistry(graph)
        geo = self.encode(x, n, e).float()
        if self.training:
            geo = geo * F.dropout(torch.ones_like(geo[:, :1]), 0.15, True)
        return self.fusion(torch.cat((chem, geo), 1)).float()

    def parameters_at(self, t, prior=None):
        cap, entropy, heat = t.float().reshape(-1, 2, 3, 6).unbind(2)
        a = positive(0.94 + cap)
        h = self.ref_heat * positive(0.54 + 0.38 * heat)
        # An enthalpic term plus a free learned correction at 298 K. The
        # temperature derivative below uses the full predicted site heat.
        b = (self.ref_logb + self.slope + entropy + 0.17 * (h - self.ref_heat)).clamp(-15, 12).exp()
        return a, b, h

    def forward(self, x, n, e, graph, details=False):
        t = self.head(self.features(x, n, e, graph))
        par = self.parameters_at(t)
        out = torch.cat([v.flatten(1).index_select(1, self.q_index) for v in pure(*par, self.q_pressure)], 1)
        return (out, par) if details else out

    def objective(self, z, y, sd):
        err = (z - y.nan_to_num()) / sd
        penalty = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.28, reduction="none")
        ok = y.isfinite()
        scale = 0.08 * sd[:7]
        relative = (torch.log1p(z[:, :7] / scale) - torch.log1p(y[:, :7] / scale)).abs()
        return penalty[:, :7].mean() + 0.58 * (penalty[:, 7:] * ok[:, 7:]).mean() + 0.13 * relative.mean()
