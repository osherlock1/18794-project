"""PartAttentionModel from notebooks/final-model.ipynb, with a switch for the cross-part step.

cross_mode="self":  the notebook's model (self-attention over the P part tokens of each frame).
cross_mode="cross": true cross-attention between parts (queries from one part, keys / values from the other parts
                    at every frame <= t), like CrossPartBlock in src/models.py but causal.

Input: dom (B, L, 72), nondom (B, L, 72), face (B, L, 184), mask (B, 3, L) from part_attention_data.features.
Output: logits for every step (B, L // 2, n_cls); the prediction for a clip is the one at its last real step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PartEmbedder(nn.Module):
    """Causal masked 1D CNN for one part: (B, L, in_dim) -> (B, L // 2, d) and the pooled mask (B, L // 2)."""

    def __init__(self, in_dim, d=192, k=5, n_layers=3):
        super().__init__()
        self.k = k
        dims = [in_dim] + [d] * n_layers
        self.convs = nn.ModuleList(nn.Conv1d(dims[i], dims[i + 1], k) for i in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.act = nn.LeakyReLU()

    def forward(self, x, mask):
        m = mask.unsqueeze(1)
        x = x.transpose(1, 2)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(F.pad(x, (self.k - 1, 0)))  # left padding only: causal
            x = self.act(norm(x.transpose(1, 2)).transpose(1, 2))
            x = x.masked_fill(~m, 0.0)
        x = x.masked_fill(~m, float("-inf"))
        x = F.max_pool1d(x, 2)
        m2 = F.max_pool1d(m.float(), 2).bool()
        x = x.masked_fill(~m2, 0.0)
        return x.transpose(1, 2), m2.squeeze(1)


def precompute_rotary_matrix(T_max=64, dim=48, base=1000):
    i = torch.arange(0, dim // 2, dtype=torch.float)
    theta = 1 / (base ** (2 * i / dim))
    t = torch.arange(0, T_max, dtype=torch.float)
    angles = torch.outer(t, theta)
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (T_max, dim // 2, 2)


def apply_rotary_emb(x, rope_cache):
    """Rotate pairs of channels by an angle that grows with the position along dim -2."""
    T = x.shape[-2]
    cos, sin = rope_cache[:T, :, 0], rope_cache[:T, :, 1]
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x1, x2 = xf[..., 0], xf[..., 1]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return out.flatten(-2).type_as(x)


class AttentionModule(nn.Module):
    """Multi-head self-attention. T > 8: temporal attention (SDPA); otherwise the small cross-part case (P = 3)."""

    def __init__(self, n_head, d=192, attn_p=0.2, resid_p=0.2):
        super().__init__()
        self.n_head = n_head
        self.d = d
        self.head_dim = d // n_head
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.proj = nn.Linear(self.d, self.d)
        self.attn_p = attn_p
        self.resid_drop = nn.Dropout(resid_p)

    def forward(self, x, mask, rope_cache=None):
        B, T, C = x.size()
        qkv = self.qkv(x).view(B, T, self.n_head, 3 * self.head_dim).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)

        if rope_cache is not None:
            q = apply_rotary_emb(q, rope_cache)
            k = apply_rotary_emb(k, rope_cache)

        if T > 8:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.attn_p if self.training else 0.0
            )
        else:  # cross-part attention, P = 3
            att = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (q.shape[-1] ** -0.5)  # (N, h, 3, 3)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            att = F.dropout(att, self.attn_p, self.training)
            y = (att.unsqueeze(-1) * v.unsqueeze(-3)).sum(-2)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class CrossPartAttention(nn.Module):
    """True cross-attention between parts (replaces the 3-token self-attention at each frame).

    For each part p: queries come from part p's tokens, keys / values from the tokens of every *other* part at
    every frame <= t (causal, so the last-step logits stay valid for streaming). Each part has its own q / kv / out
    projections ("each part asks its own questions"). RoPE is applied over time, so the scores depend on how far
    apart the two frames are. Input (B, P, T, d) -> output (B, P, T, d).
    """

    def __init__(self, n_parts, n_head, d=192, attn_p=0.2, resid_p=0.2):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d // n_head
        self.q = nn.ModuleList(nn.Linear(d, d) for _ in range(n_parts))
        self.kv = nn.ModuleList(nn.Linear(d, 2 * d) for _ in range(n_parts))
        self.proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_parts))
        self.attn_p = attn_p
        self.resid_drop = nn.Dropout(resid_p)

    def forward(self, x, mask, rope_cache=None):
        # x: (B, P, T, d), mask: (B, P, T, (P-1)*T) from build_cross_mask, True = may attend
        B, P, T, d = x.shape
        h, hd = self.n_head, self.head_dim
        outs = []
        for p in range(P):
            others = [j for j in range(P) if j != p]
            q = self.q[p](x[:, p]).view(B, T, h, hd).transpose(1, 2)  # (B, h, T, hd)
            kv = self.kv[p](x[:, others]).view(B, P - 1, T, h, 2 * hd).permute(0, 3, 1, 2, 4)  # (B, h, P-1, T, 2hd)
            k, v = kv.chunk(2, dim=-1)  # (B, h, P-1, T, hd)

            if rope_cache is not None:
                q = apply_rotary_emb(q, rope_cache)
                k = apply_rotary_emb(k, rope_cache)  # rotates along T

            k = k.reshape(B, h, (P - 1) * T, hd)
            v = v.reshape(B, h, (P - 1) * T, hd)

            # a query with no valid key (other parts missing in every frame so far) would softmax over nothing
            # and give NaN: let it attend anywhere, then zero its output below
            allowed = mask[:, p]  # (B, T, (P-1)*T)
            has_key = allowed.any(-1)  # (B, T)
            attn_mask = (allowed | ~has_key[..., None]).unsqueeze(1)  # (B, 1, T, (P-1)*T)

            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.attn_p if self.training else 0.0
            )
            y = self.proj[p](y.transpose(1, 2).reshape(B, T, d))
            outs.append(y.masked_fill(~has_key[..., None], 0.0))

        return self.resid_drop(torch.stack(outs, dim=1))


def build_temporal_mask(pooled_mask):
    """(B, P, T) -> (B*P, 1, T, T): causal, only present keys, and always the token itself (no empty rows)."""
    device = pooled_mask.device
    B, P, T = pooled_mask.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    diag = torch.eye(T, dtype=torch.bool, device=device)
    key_valid = pooled_mask.reshape(B * P, T)[:, None, None, :]
    return (causal & key_valid) | diag


def build_part_mask(pooled_mask):
    """(B, P, T) -> (B*T, 1, 1, P): only present parts, and always the part itself."""
    device = pooled_mask.device
    B, P, T = pooled_mask.shape
    diag = torch.eye(P, dtype=torch.bool, device=device)
    key_valid = pooled_mask.transpose(1, 2).reshape(B * T, P)[:, None, None, :]
    return key_valid | diag


def build_cross_mask(pooled_mask):
    """(B, P, T) -> (B, P, T, (P-1)*T): part p at step t may attend to part j != p at step s if s <= t and part j
    is present at s. Keys are ordered (other part, step), the same order CrossPartAttention flattens them in."""
    device = pooled_mask.device
    B, P, T = pooled_mask.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))  # [t, s] = s <= t
    masks = []
    for p in range(P):
        others = [j for j in range(P) if j != p]
        key_valid = pooled_mask[:, others]  # (B, P-1, T)
        m = causal[None, :, None, :] & key_valid[:, None, :, :]  # (B, T, P-1, T)
        masks.append(m.reshape(B, T, (P - 1) * T))
    return torch.stack(masks, dim=1)


class FactorizedBlock(nn.Module):
    """Pre-norm block: temporal self-attention per part, then the cross-part step, then a feed-forward layer."""

    def __init__(self, n_heads, d=192, dropout=0.2, drop_path=0.0, cross_mode="self", n_parts=3):
        super().__init__()
        self.cross_mode = cross_mode

        self.ln1 = nn.LayerNorm(d)
        self.temporalAttn = AttentionModule(n_heads, d, attn_p=dropout, resid_p=dropout)

        self.ln2 = nn.LayerNorm(d)
        if cross_mode == "cross":  # true cross-attention: Q from one part, K/V from the other parts
            self.crossAttn = CrossPartAttention(n_parts, n_heads, d, attn_p=dropout, resid_p=dropout)
        elif cross_mode == "self":  # notebook: self-attention over the P part tokens of each frame
            self.crossAttn = AttentionModule(n_heads, d, attn_p=dropout, resid_p=dropout)
        else:
            raise ValueError(f"cross_mode must be 'self' or 'cross', got {cross_mode!r}")

        self.ln3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d, d), nn.Dropout(dropout),
        )
        self.dp = drop_path

    def _drop(self, y):
        """Drop path: skip the whole branch for some samples during training."""
        if self.dp == 0.0 or not self.training:
            return y
        keep = 1.0 - self.dp
        mask = y.new_empty(y.shape[0], 1, 1, 1).bernoulli_(keep)
        return y * mask / keep

    def forward(self, x, t_mask, p_mask, rope_cache):
        B, P, T, d = x.shape

        h = self.ln1(x).reshape(B * P, T, d)
        h = self.temporalAttn(h, t_mask, rope_cache).reshape(B, P, T, d)
        x = x + self._drop(h)

        if self.cross_mode == "cross":
            h = self.crossAttn(self.ln2(x), p_mask, rope_cache)  # p_mask from build_cross_mask
        else:
            h = self.ln2(x).transpose(1, 2).reshape(B * T, P, d)
            h = self.crossAttn(h, p_mask, None).reshape(B, T, P, d).transpose(1, 2)
        x = x + self._drop(h)

        x = x + self._drop(self.ffn(self.ln3(x)))
        return x


class Readout(nn.Module):
    """Causal running mean over present steps of each part, concatenate the parts, classify every step."""

    def __init__(self, n_parts=3, d=192, num_classes=250, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(n_parts * d)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(n_parts * d, num_classes)

    def forward(self, x, mask):
        B, P, T, d = x.shape
        in_dtype = x.dtype

        w = mask.unsqueeze(-1).float()
        csum = torch.cumsum(x.float() * w, dim=2)
        cnt = torch.cumsum(w, dim=2).clamp(min=1.0)
        x = (csum / cnt).to(in_dtype)

        x = x.transpose(1, 2).reshape(B, T, P * d)
        return self.linear(self.drop(self.norm(x)))


def last_step_logits(logits, lengths):
    """(B, L // 2, n_cls) step logits, (B,) frame lengths -> (B, n_cls) logits at each clip's last real step."""
    idx = (lengths // 2 - 1).clamp(min=0).to(logits.device)
    return logits[torch.arange(logits.size(0), device=logits.device), idx]


class PartAttentionModel(nn.Module):
    def __init__(self, n_cls, d=192, n_heads=4, n_blocks=3, dropout=0.2, drop_path=0.1,
                 T_max=64, rope_base=1000, n_parts=3, hand_dim=72, face_dim=184, cross_mode="self"):
        super().__init__()
        self.cross_mode = cross_mode
        self.emb_dom = PartEmbedder(hand_dim, d)
        self.emb_nondom = PartEmbedder(hand_dim, d)
        self.emb_face = PartEmbedder(face_dim, d)

        self.part_emb = nn.Parameter(torch.zeros(1, n_parts, 1, d))
        nn.init.trunc_normal_(self.part_emb, std=0.02)

        self.register_buffer(
            "rope_cache",
            precompute_rotary_matrix(T_max=T_max, dim=d // n_heads, base=rope_base),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            [FactorizedBlock(n_heads=n_heads, d=d, dropout=dropout, drop_path=drop_path,
                             cross_mode=cross_mode, n_parts=n_parts) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.readout = Readout(d=d, n_parts=n_parts, num_classes=n_cls, dropout=dropout)

    def forward(self, dom, nondom, face, mask):
        x_dom, m_dom = self.emb_dom(dom, mask[:, 0])
        x_non, m_non = self.emb_nondom(nondom, mask[:, 1])
        x_face, m_face = self.emb_face(face, mask[:, 2])

        x = torch.stack([x_dom, x_non, x_face], dim=1)  # (B, P, T, d)
        m = torch.stack([m_dom, m_non, m_face], dim=1)  # (B, P, T)
        x = x + self.part_emb
        T = x.shape[2]

        t_mask = build_temporal_mask(m)
        p_mask = build_cross_mask(m) if self.cross_mode == "cross" else build_part_mask(m)
        rope = self.rope_cache[:T]

        for block in self.blocks:
            x = block(x, t_mask, p_mask, rope)

        x = self.final_norm(x)
        return self.readout(x, m)
