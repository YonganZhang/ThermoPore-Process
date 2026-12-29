"""Sensitivity trial. Explicit low-pressure residual for pure gases.

The probe is a reference, not a thermodynamic measurement. A shared
capacity scale is tied to free volume. The predicted Henry coefficient
is partitioned over sites. No measured Henry or heat is an input.
"""

import torch

from arch_net import PoreCavNet, positive


class AffinityNet(PoreCavNet):
    def parameters_at(self, t, prior):
        if not self.ispure:
            return super().parameters_at(t, prior)
        cap, energy, heat = t.reshape(-1, 4, 3, 6).unbind(2)
        free, k = prior[:, :4, None], prior[:, 4:, None]
        # Distinct site fractions and residual affinity, with no upper bound on heat.
        a = positive(cap + 0.8) * self.scale * free
        fraction = torch.softmax(self.slope + energy, dim=-1)
        b = k * (energy.mean(2, keepdim=True).clamp(-9, 9)).exp() * fraction / a
        return a, b, self.href * positive(0.54 + 0.35 * heat)

    def loss(self, z, y):
        loss = super().loss(z, y)
        if not self.ispure or self.mode == "direct":
            return loss
        scale = 0.1 * self.target_std[:14].clamp_min(0.0001)
        rel = (torch.log1p(z[:, :14] / scale) - torch.log1p(y[:, :14] / scale)).abs()
        return loss + 0.14 * rel.mean()


def anchor(x):
    # First two moment banks are scaled by 0.55 and 1.0.
    lnz = x[:, 40:46].clamp(-12, 15)
    rho = x[:, 6]
    coeff = (6.02214076e-4 * 1.0e5) / (8.314462618 * 298 * rho)
    logk = coeff.log()
    # Neutral effective probes only, residuals learn guest and charge effects.
    k = (
        torch.stack(
            [
                logk + lnz[:, 0] + 1.4,
                logk + lnz[:, 0],
                logk + 0.7 * lnz[:, 1] + 0.3 * lnz[:, 4],
                lnz[:, 2] + 2.5,
            ],
            1,
        )
        .clamp(-6, 5)
        .exp()
    )
    void = x[:, 168].clamp(0.04, 1.0)
    scale = (void / rho * 0.65).clamp(0.15, 4)
    return torch.cat([torch.stack([scale, scale, scale, void * 1.5], 1), k], 1)
