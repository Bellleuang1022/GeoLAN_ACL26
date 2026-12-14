# code/losses/kt_cw.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KTCWConfig:
    """
    KT-CW (Semantic Collapse / Cone-Wolff) regularizer.

    Two implementations:
      - mode="stochastic": Stochastic Wolff-style estimator using random probes u ~ Unif(S^{d-1})
        and matching expected squared projection energy E[(<z,u>)^2] = 1/d for unit z,u.
      - mode="gram": Low-sample Gram penalty (cosine Gram close to I) with an optional
        duplicate-token mask to permit legitimate similarity.
    """
    mode: str = "stochastic"         # "stochastic" | "gram"

    # Token sampling
    token_sample_size: int = 4096    # number of tokens sampled across batch*seq

    # Stochastic estimator
    num_probes: int = 64             # number of random probes u
    phi: str = "square"              # "square" (recommended) | "abs" | "identity"
    probe_seed: int = 0

    # Gram estimator
    allow_duplicate_tokens: bool = True
    gram_temperature: float = 1.0

    eps: float = 1e-8


class KTCWLoss(nn.Module):
    def __init__(self, hidden_size: int, cfg: KTCWConfig):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cfg = cfg
        self.register_buffer("_dummy", torch.zeros(1), persistent=False)
        self._call_count = 0  # Counter for varying probe seed each call

    def _sample_tokens(
        self,
        z: torch.Tensor,              # [B, T, D]
        attention_mask: torch.Tensor, # [B, T]
        input_ids: Optional[torch.Tensor] = None,  # [B, T]
    ):
        b, t, d = z.shape
        device = z.device

        mask = attention_mask.bool().view(-1)  # [B*T]
        z_flat = z.reshape(-1, d)
        idx_all = torch.nonzero(mask, as_tuple=False).squeeze(-1)

        if idx_all.numel() == 0:
            return z_flat[:0], None

        k = min(self.cfg.token_sample_size, int(idx_all.numel()))
        perm = torch.randperm(idx_all.numel(), device=device)[:k]
        idx = idx_all[perm]

        z_s = z_flat[idx]  # [k, d]

        ids_s = None
        if input_ids is not None:
            ids_s = input_ids.view(-1)[idx]  # [k]

        return z_s, ids_s

    def forward(
        self,
        z: torch.Tensor,                 # [B, T, D]
        attention_mask: torch.Tensor,    # [B, T]
        input_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self.cfg

        z_s, ids_s = self._sample_tokens(z, attention_mask, input_ids=input_ids)
        if z_s.numel() == 0:
            return z.new_tensor(0.0)

        z_s = F.normalize(z_s, dim=-1, eps=cfg.eps)  # [N, D]

        if cfg.mode == "stochastic":
            # Vary seed each call for better variance estimation
            self._call_count += 1
            gen = torch.Generator(device=z_s.device)
            gen.manual_seed(int(cfg.probe_seed) + self._call_count * 10007)

            u = torch.randn((cfg.num_probes, self.hidden_size), device=z_s.device, dtype=z_s.dtype, generator=gen)
            u = F.normalize(u, dim=-1, eps=cfg.eps)  # [P, D]

            proj = z_s @ u.t()  # [N, P]

            if cfg.phi == "square":
                val = proj.pow(2)
                expected = 1.0 / float(self.hidden_size)
            elif cfg.phi == "abs":
                val = proj.abs()
                expected = float(val.detach().mean().item())
            elif cfg.phi == "identity":
                val = proj
                expected = 0.0
            else:
                raise ValueError(f"Unknown phi={cfg.phi}")

            s = val.mean(dim=0)  # [P]
            loss = (s - expected).pow(2).mean()
            # Scale by d^2 to bring loss to O(1) range for visibility
            # (deviation from expected ~1/d means raw loss ~1/d^4)
            return loss * float(self.hidden_size ** 2)

        if cfg.mode == "gram":
            g = z_s @ z_s.t()  # [N, N]

            if cfg.gram_temperature and cfg.gram_temperature != 1.0:
                g = g / float(cfg.gram_temperature)

            m = torch.ones_like(g, dtype=g.dtype)
            m.fill_diagonal_(0.0)

            if cfg.allow_duplicate_tokens and ids_s is not None:
                eq = (ids_s.view(-1, 1) == ids_s.view(1, -1)).to(g.dtype)
                m = m * (1.0 - eq)

            off = (g * m).pow(2).sum()
            denom = m.sum().clamp_min(1.0)
            return off / denom

        raise ValueError(f"Unknown mode={cfg.mode}")
