# code/losses/kt_attn.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class KTAttnConfig:
    """
    KT-Attn regularizer configuration.

    token_sample_size:
        Number of query/key tokens to sample per sequence (nq=nk=token_sample_size).
        The regularizer operates on a (nq x nk) attention submatrix per head.

    seed:
        Base seed for deterministic sampling (varies across calls via internal counter).

    eps:
        Numerical stability.

    allow_replacement:
        If True, sampling uses replacement when valid tokens < token_sample_size.

    mode:
        - "qk_sample": preferred; builds a sampled attention submatrix from Q,K without
          materializing full T x T attentions.
        - "full": accepts a full attention tensor [B,H,T,T] (not recommended for long T).
    """
    token_sample_size: int = 64
    seed: int = 0
    eps: float = 1e-8
    allow_replacement: bool = True
    mode: str = "qk_sample"  # "qk_sample" | "full"


def _svdvals(x: torch.Tensor) -> torch.Tensor:
    # x: [..., m, n] -> [..., min(m,n)]
    # torch.linalg.svdvals exists on recent PyTorch; fall back if needed.
    # Note: SVD may not support all dtypes (e.g., bfloat16), so convert to float32 if needed.
    original_dtype = x.dtype
    if x.dtype not in (torch.float32, torch.float64):
        x = x.to(torch.float32)
    
    if hasattr(torch.linalg, "svdvals"):
        s = torch.linalg.svdvals(x)
    else:
        # fallback
        s = torch.linalg.svd(x, full_matrices=False).S
    
    # Convert back to original dtype if needed
    if s.dtype != original_dtype:
        s = s.to(original_dtype)
    
    return s


def _spectral_entropy_loss(attn: torch.Tensor, eps: float) -> torch.Tensor:
    """
    attn: [B, H, nq, nk], row-stochastic (softmax over last dim).
    Returns: scalar loss
    """
    # singular values: [B,H,r]
    s = _svdvals(attn)
    s = torch.clamp(s, min=0.0)

    # normalize spectrum
    z = s / (s.sum(dim=-1, keepdim=True) + eps)
    ent = -(z * torch.log(z + eps)).sum(dim=-1)  # [B,H]

    # target max entropy is log(r)
    r = attn.shape[-2] if attn.shape[-2] < attn.shape[-1] else attn.shape[-1]
    target = math.log(max(2, int(r)))

    loss = (ent.new_tensor(target) - ent) ** 2  # [B,H]
    return loss.mean()


def _get_qk_from_layer(layer_module: nn.Module, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Extract Q,K from a LLaMA-style decoder layer given its *input* hidden states.

    Returns:
        q: [B, H, T, D]
        k: [B, H, T, D]
        head_dim: int
    """
    # LLaMA HF structure: layer.self_attn.{q_proj,k_proj}, and layer.input_layernorm
    if not hasattr(layer_module, "self_attn"):
        raise ValueError("KTAttnLoss(qk_sample) expects a decoder layer with .self_attn (LLaMA-style).")

    attn = layer_module.self_attn
    if not (hasattr(attn, "q_proj") and hasattr(attn, "k_proj")):
        raise ValueError("Layer self_attn must have q_proj and k_proj (LLaMA-style).")

    # Apply the same layernorm used before attention, if present
    if hasattr(layer_module, "input_layernorm"):
        hs = layer_module.input_layernorm(hidden_states)
    else:
        hs = hidden_states

    # Cast to match attention module dtype (handles mixed precision training)
    hs = hs.to(attn.q_proj.weight.dtype)

    B, T, _ = hs.shape

    q = attn.q_proj(hs)
    k = attn.k_proj(hs)

    # infer head layout
    num_heads = getattr(attn, "num_heads", None)
    head_dim = getattr(attn, "head_dim", None)
    num_key_value_heads = getattr(attn, "num_key_value_heads", None)

    if num_heads is None or head_dim is None:
        # fallback: infer from projection shape and config-like attrs
        # q is [B,T, H*D]
        if hasattr(attn, "config") and hasattr(attn.config, "num_attention_heads"):
            num_heads = int(attn.config.num_attention_heads)
        else:
            raise ValueError("Could not infer num_heads; expected attn.num_heads or attn.config.num_attention_heads.")
        head_dim = q.shape[-1] // num_heads
    
    # Handle Grouped Query Attention (GQA) where K/V have fewer heads than Q
    if num_key_value_heads is None:
        # Try to infer from config
        if hasattr(attn, "config") and hasattr(attn.config, "num_key_value_heads"):
            num_key_value_heads = int(attn.config.num_key_value_heads)
        else:
            # Fallback: infer from k projection output size
            num_key_value_heads = k.shape[-1] // head_dim

    q = q.view(B, T, num_heads, head_dim).transpose(1, 2).contiguous()  # [B,H,T,D]
    k = k.view(B, T, num_key_value_heads, head_dim).transpose(1, 2).contiguous()  # [B,H_kv,T,D]
    
    # For GQA, repeat K heads to match Q heads
    if num_key_value_heads < num_heads:
        # Repeat each k head to match the corresponding q heads
        num_groups = num_heads // num_key_value_heads
        k = k.repeat_interleave(num_groups, dim=1)  # [B,H,T,D]
    
    return q, k, int(head_dim)


def _sample_indices(
    attention_mask: torch.Tensor,
    n: int,
    *,
    allow_replacement: bool,
    gen: torch.Generator,
) -> torch.Tensor:
    """
    attention_mask: [B,T] with 1 for valid tokens.
    Returns idx: [B,n] (indices into T)
    """
    B, T = attention_mask.shape
    idx_out = []
    weights = attention_mask.to(dtype=torch.float32)

    for b in range(B):
        w = weights[b]
        valid = int((w > 0).sum().item())
        if valid <= 0:
            # degenerate: just pick zeros
            idx = torch.zeros((n,), dtype=torch.long, device=attention_mask.device)
            idx_out.append(idx)
            continue

        replacement = allow_replacement or (valid < n)
        # torch.multinomial expects non-negative weights; mask already provides that.
        idx = torch.multinomial(w, num_samples=n, replacement=replacement, generator=gen)
        idx_out.append(idx)

    return torch.stack(idx_out, dim=0)  # [B,n]


class KTAttnLoss(nn.Module):
    """
    KT-Attn loss.

    Preferred usage (OOM-safe):
        loss = ktattn.from_hidden(layer_module, hidden_states_in, attention_mask)

    Backward-compatible (NOT OOM-safe for long seq_len):
        loss = ktattn(attn_full, attention_mask=...)
    """

    def __init__(self, cfg: KTAttnConfig):
        super().__init__()
        if cfg.token_sample_size <= 0:
            raise ValueError("token_sample_size must be > 0")
        if cfg.mode not in ("qk_sample", "full"):
            raise ValueError("mode must be 'qk_sample' or 'full'")
        self.cfg = cfg
        self._call_idx = 0

    def _generator(self, device: torch.device) -> torch.Generator:
        # deterministic-but-changing stream: seed + call counter
        g = torch.Generator(device=device)
        g.manual_seed(int(self.cfg.seed) + 10_000 * int(self._call_idx))
        return g

    def from_hidden(
        self,
        layer_module: nn.Module,
        hidden_states_in: torch.Tensor,     # [B,T,d_model] = input to this layer
        attention_mask: torch.Tensor,       # [B,T]
    ) -> torch.Tensor:
        """
        Build a small attention submatrix from Q,K projections and apply spectral-entropy loss.
        """
        self._call_idx += 1
        B, T, _ = hidden_states_in.shape
        device = hidden_states_in.device

        q, k, head_dim = _get_qk_from_layer(layer_module, hidden_states_in)  # [B,H,T,D]

        n = min(int(self.cfg.token_sample_size), int(T))
        gen = self._generator(device)

        idx_q = _sample_indices(attention_mask, n, allow_replacement=self.cfg.allow_replacement, gen=gen)  # [B,n]
        idx_k = _sample_indices(attention_mask, n, allow_replacement=self.cfg.allow_replacement, gen=gen)  # [B,n]

        # gather q,k at sampled positions
        # q: [B,H,T,D] -> [B,H,n,D]
        idx_q_e = idx_q[:, None, :, None].expand(B, q.shape[1], n, q.shape[-1])
        idx_k_e = idx_k[:, None, :, None].expand(B, k.shape[1], n, k.shape[-1])
        q_s = torch.gather(q, dim=2, index=idx_q_e)
        k_s = torch.gather(k, dim=2, index=idx_k_e)

        # logits: [B,H,n,n]
        logits = torch.matmul(q_s, k_s.transpose(-1, -2)) / math.sqrt(max(1, head_dim))

        # key masking is already enforced by sampling only valid tokens; softmax over keys
        attn = torch.softmax(logits, dim=-1)

        return _spectral_entropy_loss(attn, eps=self.cfg.eps)

    def forward(self, attn_full: torch.Tensor, *, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Full-attention path (discouraged). attn_full is expected to be [B,H,T,T] or [B,H,n,n].
        """
        if attn_full.dim() != 4:
            raise ValueError("attn_full must be a 4D tensor [B,H,T,T]")

        self._call_idx += 1
        attn = attn_full

        # If a very large T was provided, optionally subsample for compute (but this does not
        # avoid the upstream memory cost of materializing attn_full).
        B, H, Tq, Tk = attn.shape
        n = min(int(self.cfg.token_sample_size), int(Tq), int(Tk))
        if (Tq != n) or (Tk != n):
            device = attn.device
            gen = self._generator(device)
            if attention_mask is None:
                # uniform indices
                idx_q = torch.randint(0, Tq, (B, n), generator=gen, device=device)
                idx_k = torch.randint(0, Tk, (B, n), generator=gen, device=device)
            else:
                idx_q = _sample_indices(attention_mask, n, allow_replacement=True, gen=gen)
                idx_k = _sample_indices(attention_mask, n, allow_replacement=True, gen=gen)

            idx_q_e = idx_q[:, None, :, None].expand(B, H, n, Tk)
            attn = torch.gather(attn, dim=2, index=idx_q_e)  # [B,H,n,Tk]
            idx_k_e = idx_k[:, None, None, :].expand(B, H, n, n)
            attn = torch.gather(attn, dim=3, index=idx_k_e)  # [B,H,n,n]

        # ensure row-stochastic
        attn = attn / (attn.sum(dim=-1, keepdim=True) + self.cfg.eps)
        return _spectral_entropy_loss(attn, eps=self.cfg.eps)
