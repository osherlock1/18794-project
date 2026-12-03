import json
import numpy as np
import torch
import torch.nn as nn
import math 

base = "."  
with open(f"{base}/selected_landmarks.json", "r") as f:
    groups = json.load(f)["groups"]

GROUPS = list(groups.keys())
IDX_SLICES = {g: groups[g] for g in GROUPS}

MAX_LEN     = 64

S = {g: np.arange(*v) if len(v) == 2 else np.asarray(v) for g, v in IDX_SLICES.items()}
MCPS, TIPS = [5, 9, 13, 17], [4, 8, 12, 16, 20]
ASPECT = 0.75
T_MAX = 2 * MAX_LEN            # 128 frames in -> MAX_LEN = 64 tokens after MaxPool(2)
PARTS = ("dom", "nondom", "face")

# ===== Data pipeline: CPU slices clips, GPU augments and builds features =====
# Replaces the augmentation cell and the feature builder cell. Needs the constants cell (S, MCPS, TIPS, ASPECT,
# T_MAX, PARTS). `features` is the one feature function: training, validation, prepare and the demo (CPU, B = 1).
DOM, NONDOM = S["right_hand"].tolist(), S["left_hand"].tolist()
FACE = np.r_[S["lips"], S["eyes"], S["eyebrows"]].tolist()
RH, LH = DOM[0], NONDOM[0]                                 # wrists
NOSE_F, EAR_L, EAR_R = map(int, S["face_anchors"][:3])     # face-mesh 1, 234, 454
NOSE_P, SH_L, SH_R = map(int, S["pose"][:3])               # pose 0, 11, 12


def prep_clip(clip):
    """Trim no-hand ends, stride to <= T_MAX frames, pad to even length. Stays in raw coordinates."""
    hands = np.flatnonzero(np.isfinite(clip[:, [RH, LH], 0]).any(1))
    clip = clip[hands[0]:hands[-1] + 1]
    stride = math.ceil(len(clip) / T_MAX)
    clip = clip[::stride]
    if len(clip) % 2:
        clip = np.concatenate([clip, np.full_like(clip[:1], np.nan)])
    return torch.from_numpy(np.ascontiguousarray(clip, np.float32)), stride

def raw_features(raw, strides, default_scale):
    """(B, L, 144, 2) raw coords (NaN = missing / padding), (B,) strides -> unnormalized
    {dom (B, L, 72), nondom (B, L, 72), face (B, L, 184)} (NaN where undefined) and mask (B, 3, L)."""
    clip = raw * torch.tensor([ASPECT, 1.0], device=raw.device)
    L, ok = clip.shape[1], torch.isfinite(clip).all(-1)
    mask = torch.stack([ok[:, :, DOM].all(-1), ok[:, :, NONDOM].all(-1), ok[:, :, FACE].all(-1)], 1)
    nose = torch.where(clip[:, :, NOSE_P].isnan(), clip[:, :, NOSE_F], clip[:, :, NOSE_P])
    shoulder = (clip[:, :, SH_L] + clip[:, :, SH_R]) / 2
    width = (clip[:, :, EAR_L] - clip[:, :, EAR_R]).norm(dim=-1)

    # causal running median of face width over frames 0..t (mean of the two middles, like np.nanmedian)
    use = torch.ones(L, L, dtype=torch.bool, device=raw.device).tril() & width.isfinite()[:, None, :]
    v = torch.where(use, width[:, None, :], torch.inf).sort(-1).values
    cnt = use.sum(-1, keepdim=True)
    med = (v.gather(-1, ((cnt - 1) // 2).clamp(min=0)) + v.gather(-1, cnt // 2)) / 2
    scale = torch.where(cnt > 0, med, default_scale)                                   # (B, L, 1)

    def hand(idx, other_wrist):
        pts = clip[:, :, idx]
        w = pts[:, :, 0]
        rel = pts - w[:, :, None]
        size = rel[:, :, MCPS].norm(dim=-1).mean(-1)[..., None, None]
        loc = torch.cat([w - nose, (pts[:, :, TIPS] - nose[:, :, None]).flatten(2),
                         w - shoulder, other_wrist - w], -1) / scale                    # 16
        vel = torch.cat([torch.zeros_like(loc[:, :1]), (loc[:, 1:] - loc[:, :-1]) / strides[:, None, None]], 1)
        return torch.cat([(rel[:, :, 1:] / size).flatten(2), loc, vel], -1)            # 40 + 16 + 16

    face = ((clip[:, :, FACE] - clip[:, :, NOSE_F:NOSE_F + 1]) / width[..., None, None]).flatten(2)
    return {"dom": hand(DOM, clip[:, :, LH]), "nondom": hand(NONDOM, clip[:, :, RH]), "face": face}, mask


def features(raw, strides, norm):
    """raw_features -> z-score -> 0 where masked or NaN. Run in float32. Returns dom, nondom, face, mask."""
    f, mask = raw_features(raw, strides, norm["default_scale"])
    z = [torch.where(mask[:, j, :, None], (f[p] - norm[p][0]) / norm[p][1], 0.0) for j, p in enumerate(PARTS)]
    return (*(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in z), mask)


class PartEmbedder(nn.Module):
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
            x = conv(F.pad(x, (self.k - 1, 0)))      
            x = self.act(norm(x.transpose(1, 2)).transpose(1, 2))
            x = x.masked_fill(~m, 0.0)         
        x = x.masked_fill(~m, float("-inf"))
        x = F.max_pool1d(x, 2)                   
        m2 = F.max_pool1d(m.float(), 2).bool()      
        x = x.masked_fill(~m2, 0.0)               
        return x.transpose(1, 2), m2.squeeze(1)      

def precompute_rotary_matrix(T_max=64, dim=48, base=1000):

    i = torch.arange(0, dim // 2, dtype=torch.float)
    theta = 1/(base ** (2 * i / dim))

    t = torch.arange(0, T_max, dtype=torch.float)
    angles = torch.outer(t, theta)

    rope_cache = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

    return rope_cache

def apply_rotary_emb(x, rope_cache):
    T = x.shape[-2]
    
    cos, sin = rope_cache[:T, :, 0], rope_cache[:T, :, 1]    
    
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    
    x1, x2 = xf[..., 0], xf[..., 1]
    
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    
    return out.flatten(-2).type_as(x)

class AttentionModule(nn.Module):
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
                q, k, v, attn_mask=mask, dropout_p=self.attn_p if self.training else 0.0)
        else:                                       # cross-part attention, P = 3
            att = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (q.shape[-1] ** -0.5)   # (N, h, 3, 3)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            att = F.dropout(att, self.attn_p, self.training)
            y = (att.unsqueeze(-1) * v.unsqueeze(-3)).sum(-2) 

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

def build_temporal_mask(pooled_mask):
    device = pooled_mask.device
    B, P, T = pooled_mask.shape
    
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    diag = torch.eye(T, dtype=torch.bool, device=device) 
    key_valid = pooled_mask.reshape(B * P, T)[:, None, None, :] 
    
    return (causal & key_valid) | diag

def build_part_mask(pooled_mask):
    device = pooled_mask.device
    B, P, T = pooled_mask.shape

    diag = torch.eye(P, dtype=torch.bool, device=device)
    key_valid = pooled_mask.transpose(1, 2).reshape(B*T, P)[:, None, None, :]

    return key_valid | diag
    

# In[ ]:


class FactorizedBlock(nn.Module):
    def __init__(self, n_heads, d=192, dropout=0.2, drop_path=0.0):
        super().__init__()

        self.ln1 = nn.LayerNorm(d)
        self.temporalAttn = AttentionModule(n_heads, attn_p=dropout, resid_p=dropout)

        self.ln2 = nn.LayerNorm(d)
        self.crossAttn = AttentionModule(n_heads, attn_p=dropout, resid_p=dropout)
        
        self.ln3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2*d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2*d, d), nn.Dropout(dropout)
        )
        self.dp = drop_path

    def _drop(self, y):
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

        h = self.ln2(x).transpose(1, 2).reshape(B * T, P, d)
        h = self.crossAttn(h, p_mask, None).reshape(B, T, P, d).transpose(1, 2)
        x = x + self._drop(h)

        x = x + self._drop(self.ffn(self.ln3(x)))
        return x

class Readout(nn.Module):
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

class PartAttentionModel(nn.Module):
    def __init__(self, n_cls, d=192, n_heads=4, n_blocks=3, dropout=0.2,
                 T_max=64, rope_base=1000, n_parts=3,
                 hand_dim=72, face_dim=184):
        super().__init__()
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
            [FactorizedBlock(n_heads=n_heads, d=d, dropout=dropout, drop_path=0.1) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.readout = Readout(d=d, n_parts=n_parts, num_classes=n_cls, dropout=dropout)

    def forward(self, dom, nondom, face, mask):
        x_dom, m_dom = self.emb_dom(dom, mask[:, 0])          
        x_non, m_non = self.emb_nondom(nondom, mask[:, 1])
        x_face, m_face = self.emb_face(face, mask[:, 2])

        x = torch.stack([x_dom, x_non, x_face], dim=1)        
        m = torch.stack([m_dom, m_non, m_face], dim=1)       
        x = x + self.part_emb
        T = x.shape[2]

        t_mask = build_temporal_mask(m)                      
        p_mask = build_part_mask(m)                          
        rope = self.rope_cache[:T]

        for block in self.blocks:
            x = block(x, t_mask, p_mask, rope)

        x = self.final_norm(x)
        return self.readout(x, m)                           

import torch.nn.functional as F
