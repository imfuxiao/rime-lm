#!/usr/bin/env python3
"""Step 4~6: 6-Layer RoPE Causal Transformer Teacher, MicroImeGRU Student, and STE INT8 QAT."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def quant_per_channel_int8_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """STE per-output-channel symmetric INT8 quantization returning (q_ste[R,C], scale[R])."""
    max_abs = w.detach().abs().amax(dim=-1, keepdim=True)
    c127 = torch.full_like(max_abs, 127.0)
    scale = torch.where(
        max_abs < 1e-12,
        torch.zeros_like(max_abs),
        torch.clamp(max_abs / c127, min=1e-7),
    ).to(torch.float16).to(w.dtype)
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.where(
        scale > 0.0,
        torch.clamp(torch.round(w / safe_scale), -127.0, 127.0),
        torch.zeros_like(w),
    )
    scaled_w = w / safe_scale
    q_ste = scaled_w + (q - scaled_w).detach()
    return q_ste, scale.squeeze(-1)


def quant_per_token_int8_ste(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """STE per-token dynamic symmetric INT8 quantization returning (q_ste[...,C], scale[...,1])."""
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True)
    safe_max = torch.where(max_abs < 1e-12, torch.ones_like(max_abs), max_abs)
    # Use Tensor / Tensor so PyTorch emits true IEEE-754 fdiv matching NumPy & C++ (127.0f / max_abs).
    c127 = torch.full_like(safe_max, 127.0)
    scale = torch.where(max_abs < 1e-12, torch.zeros_like(max_abs), max_abs / c127)
    inv_scale = torch.where(max_abs < 1e-12, torch.zeros_like(max_abs), c127 / safe_max)
    q = torch.clamp(torch.round(x * inv_scale), -127.0, 127.0)
    scaled_x = x * inv_scale
    q_ste = scaled_x + (q - scaled_x).detach()
    return q_ste, scale


def quant_linear_ste(
    q_x: torch.Tensor,
    s_x: torch.Tensor,
    q_w: torch.Tensor,
    s_w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact integer-factored linear matching export_bin.py and C++ GruModel."""
    dot = F.linear(q_x, q_w)
    out = dot * (s_w * s_x)
    if bias is not None:
        out = out + bias
    return out


def fake_round_fp16(x: torch.Tensor) -> torch.Tensor:
    """STE FP16 rounding matching ContextCacheSlot h_fp16 storage."""
    x_fp16 = x.to(torch.float16).to(x.dtype)
    return x + (x_fp16 - x).detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_heads, T, head_dim]
        seq_len = x.size(2)
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff, bias=False)
        self.ff2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = rope.apply(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        k = rope.apply(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(attn)
        x = x + self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x


class TransformerTeacher(nn.Module):
    """Same-vocabulary 6-layer Pre-Norm RoPE Causal Transformer teacher."""

    def __init__(
        self,
        vocab_size: int = 16384,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        d_ff = d_ff or (4 * d_model)
        self.vocab_weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.vocab_weight, mean=0.0, std=0.02)
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        self.rope = RotaryEmbedding(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(input_ids, self.vocab_weight)
        for blk in self.blocks:
            x = blk(x, self.rope)
        x = self.norm_f(x)
        return F.linear(x, self.vocab_weight, self.vocab_bias)


class MicroImeGRU(nn.Module):
    """Bit-aligned 2-layer GRU student (~2.86M params, no redundant proj_in)."""

    def __init__(
        self,
        vocab_size: int = 16384,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        unigram_logp: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        self.vocab_weight = nn.Parameter(torch.empty(vocab_size, embed_dim))
        nn.init.normal_(self.vocab_weight, mean=0.0, std=0.02)
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        if unigram_logp is not None:
            with torch.no_grad():
                self.vocab_bias.copy_(torch.from_numpy(unigram_logp.astype(np.float32)))

        # Layer 0 directly consumes 128-dim embedding (fused proj_in -> W_ih[768][128]).
        self.gru0 = nn.GRU(input_size=embed_dim, hidden_size=hidden_dim, batch_first=True)
        self.gru1 = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        self.proj_out = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.rms_norm = RMSNorm(embed_dim, eps=1e-5)

    def _run_gru_layer_qat(
        self,
        gru: nn.GRU,
        x_seq: torch.Tensor,
        x_scale: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, _ = x_seq.shape
        H = self.hidden_dim
        w_ih_q, w_ih_s = quant_per_channel_int8_ste(gru.weight_ih_l0)
        w_hh_q, w_hh_s = quant_per_channel_int8_ste(gru.weight_hh_l0)
        b_ih = gru.bias_ih_l0
        b_hh = gru.bias_hh_l0

        h = torch.zeros(B, H, device=x_seq.device, dtype=x_seq.dtype)
        outs = []
        for t in range(T):
            if x_scale is not None:
                xt_q = x_seq[:, t, :]
                xt_s = x_scale[:, t, :]
            else:
                xt_q, xt_s = quant_per_token_int8_ste(x_seq[:, t, :])
            h_q, h_s = quant_per_token_int8_ste(h)
            gx = quant_linear_ste(xt_q, xt_s, w_ih_q, w_ih_s, b_ih)
            gh = quant_linear_ste(h_q, h_s, w_hh_q, w_hh_s, b_hh)
            # PyTorch GRU gate order: [r, z, n]
            r = torch.sigmoid(gx[:, :H] + gh[:, :H])
            z = torch.sigmoid(gx[:, H : 2 * H] + gh[:, H : 2 * H])
            n = torch.tanh(gx[:, 2 * H :] + r * gh[:, 2 * H :])
            h = fake_round_fp16((1.0 - z) * n + z * h)
            outs.append(h)
        return torch.stack(outs, dim=1)

    def forward(self, input_ids: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if not qat:
            x = F.embedding(input_ids, self.vocab_weight)
            h0, _ = self.gru0(x)
            h1, _ = self.gru1(h0)
            u = self.rms_norm(self.proj_out(h1))
            return F.linear(u, self.vocab_weight, self.vocab_bias)

        # QAT path: exact integer-factored weight + activation fake quantization
        # matching export_bin.py (LmBinSimulator) and C++ GruModel.
        q_vocab, s_vocab = quant_per_channel_int8_ste(self.vocab_weight)
        b_vocab = fake_round_fp16(self.vocab_bias)
        x_q = F.embedding(input_ids, q_vocab)
        x_s = F.embedding(input_ids, s_vocab.unsqueeze(-1))
        h0 = self._run_gru_layer_qat(self.gru0, x_q, x_s)
        h1 = self._run_gru_layer_qat(self.gru1, h0, None)

        q_proj, s_proj = quant_per_channel_int8_ste(self.proj_out.weight)
        h1_q, h1_s = quant_per_token_int8_ste(h1)
        proj = quant_linear_ste(h1_q, h1_s, q_proj, s_proj, None)
        u = self.rms_norm(proj)
        u_q, u_s = quant_per_token_int8_ste(u)
        return quant_linear_ste(u_q, u_s, q_vocab, s_vocab, b_vocab)
