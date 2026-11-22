"""
BINE - the model.

A decoder-only transformer, the same family of design used by Claude, GPT and Llama:
  tokens -> embedding -> N x [attention + feed-forward] -> next-token prediction

Modern parts used here:
  - RMSNorm        (simpler, faster LayerNorm)
  - RoPE           (rotary position encoding, so BINE knows word order)
  - SwiGLU         (the feed-forward block used in most modern LLMs)
  - weight tying   (input embedding and output layer share weights)
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BineConfig:
    vocab_size: int = 8192
    context: int = 512        # how many tokens BINE can "see" at once
    dim: int = 512            # width of the model
    layers: int = 8           # depth of the model
    heads: int = 8            # attention heads
    dropout: float = 0.0

    def to_dict(self):
        return asdict(self)


# size presets: pick one in train.py with --size
SIZES = {
    "tiny":   dict(dim=256, layers=6,  heads=4),   # ~6M params, quick test
    "small":  dict(dim=512, layers=8,  heads=8),   # ~30M params, laptop
    "medium": dict(dim=768, layers=12, heads=12),  # ~90M params, cloud GPU
    "large":  dict(dim=1024, layers=24, heads=16), # ~310M params, big GPU
}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).type_as(x)


def rope_tables(head_dim, context, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(context).float()
    freqs = torch.outer(t, inv)               # (context, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, heads, T, head_dim)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: BineConfig):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:          # fast generation: remember past keys/values
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        causal = cache is None or T > 1
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)


class FeedForward(nn.Module):
    def __init__(self, cfg: BineConfig):
        super().__init__()
        hidden = int(8 * cfg.dim / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.gate = nn.Linear(cfg.dim, hidden, bias=False)
        self.up = nn.Linear(cfg.dim, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: BineConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.ff = FeedForward(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        x = x + self.ff(self.norm2(x))
        return x


class Bine(nn.Module):
    def __init__(self, cfg: BineConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight   # weight tying
        cos, sin = rope_tables(cfg.dim // cfg.heads, cfg.context)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():   # GPT-2 style scaled init
            if name.endswith("out.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.layers))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, loss_mask=None, caches=None, start=0):
        B, T = idx.shape
        cos = self.rope_cos[start:start + T]
        sin = self.rope_sin[start:start + T]
        x = self.embed(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if caches is None else caches[i])
        x = self.norm(x)
        if targets is None:
            return self.head(x[:, -1:, :]), None
        logits = self.head(x).float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.view(-1), reduction="none")
        if loss_mask is not None:
            m = loss_mask.view(-1).float()
            loss = (loss * m).sum() / m.sum().clamp(min=1)
        else:
            loss = loss.mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_p=0.9,
                 stop_ids=(), repetition_penalty=1.1):
        """Yields one new token id at a time (for live streaming)."""
        self.eval()
        idx = idx[:, -(self.cfg.context - max_new):] if idx.size(1) + max_new > self.cfg.context else idx
        caches = [dict() for _ in self.blocks]
        logits, _ = self(idx, caches=caches, start=0)
        pos = idx.size(1)
        seen = idx[0].tolist()
        for _ in range(max_new):
            if pos >= self.cfg.context:
                break
            l = logits[0, -1].float().cpu()   # pick the next word on CPU (tiny + avoids an XPU driver bug)
            if repetition_penalty != 1.0:
                ids = torch.tensor(sorted(set(seen[-200:])))
                vals = l[ids]
                l[ids] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if temperature <= 0:
                nxt = int(torch.argmax(l))
            else:
                probs = F.softmax(l / temperature, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                keep = torch.cumsum(sp, 0) - sp < top_p
                sp = sp * keep
                nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
            if nxt in stop_ids:
                break
            yield nxt
            seen.append(nxt)
            logits, _ = self(torch.tensor([[nxt]], device=idx.device), caches=caches, start=pos)
            pos += 1
