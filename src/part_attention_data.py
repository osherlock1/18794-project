"""Data pipeline for PartAttentionModel, ported from notebooks/final-model.ipynb.

The CPU only slices clips (DataLoader workers); the GPU augments them and builds the features. `features` is the
one feature function, used by training, validation, `prepare` and the demo (CPU, B = 1).

Data: a folder with landmarks.npy (frames, 144, 2; NaN = missing), meta.csv (offset, length, label, split, trim_len)
and selected_landmarks.json ("groups": name -> [start, stop] into the 144 landmarks), as written by
preprocess_islr.py / popsign_extract.py.
"""
import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

MAX_LEN = 64                   # tokens after MaxPool(2)
T_MAX = 2 * MAX_LEN            # 128 frames in
PARTS = ("dom", "nondom", "face")
MCPS, TIPS = [5, 9, 13, 17], [4, 8, 12, 16, 20]   # hand landmark indices: knuckles, finger tips
ASPECT = 0.75                  # x is scaled by this to get true-aspect coordinates

P_SPEED, P_AFFINE, P_TMASK, P_CUTOUT = 0.8, 0.75, 0.5, 0.5
MIN_HAND, PAD_TO = 5, 32       # batches padded to 32 / 64 / 96 / 128 frames


class Layout:
    """Indices into the saved landmarks, from selected_landmarks.json 'groups'."""

    def __init__(self, groups):
        S = {g: np.arange(*v) if len(v) == 2 else np.asarray(v) for g, v in groups.items()}
        self.DOM, self.NONDOM = S["right_hand"].tolist(), S["left_hand"].tolist()
        self.FACE = np.r_[S["lips"], S["eyes"], S["eyebrows"]].tolist()
        self.RH, self.LH = self.DOM[0], self.NONDOM[0]                      # wrists
        self.NOSE_F, self.EAR_L, self.EAR_R = map(int, S["face_anchors"][:3])  # face-mesh 1, 234, 454
        self.NOSE_P, self.SH_L, self.SH_R = map(int, S["pose"][:3])         # pose 0, 11, 12

        # feature sizes: hand = finger shape (20 * 2) + location (16) + velocity (16); face = 2 per landmark
        self.hand_dim = 2 * (len(self.DOM) - 1) + 2 * 2 * (3 + len(TIPS))
        self.face_dim = 2 * len(self.FACE)


# ---------------------------------------------------------------- CPU: index ops only
def n_hand_frames(clip, lay):
    return int((np.isfinite(clip[:, lay.DOM]).all((1, 2)) | np.isfinite(clip[:, lay.NONDOM]).all((1, 2))).sum())


def resample(clip, rate):
    """Speed change by linear interpolation; a frame is NaN if either neighbour it blends is NaN."""
    t = np.linspace(0, len(clip) - 1, max(2, round(len(clip) * rate)))
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(clip) - 1)
    w = (t - i0).astype(np.float32)[:, None, None]
    return np.where(w == 0, clip[i0], clip[i0] * (1 - w) + clip[i1] * w)


def prep_clip(clip, lay):
    """Trim no-hand ends, stride to <= T_MAX frames, pad to even length. Stays in raw coordinates."""
    hands = np.flatnonzero(np.isfinite(clip[:, [lay.RH, lay.LH], 0]).any(1))
    clip = clip[hands[0]:hands[-1] + 1]
    stride = math.ceil(len(clip) / T_MAX)
    clip = clip[::stride]
    if len(clip) % 2:
        clip = np.concatenate([clip, np.full_like(clip[:1], np.nan)])
    return torch.from_numpy(np.ascontiguousarray(clip, np.float32)), stride


def est_len(n):
    """Length after prep_clip for (estimated) trimmed lengths n."""
    n = np.maximum(np.round(n), 1)
    L = np.ceil(n / np.ceil(n / T_MAX))
    return L + L % 2


class SignDataset(Dataset):
    """Indexed by (i, rate): rate is the speed factor drawn by the sampler, or None (no resampling)."""

    def __init__(self, data, meta, split, lay):
        m = meta[(meta.split == split) & (meta.n_hand >= MIN_HAND) & (meta.label >= 0)]
        if len(m) == 0:
            raise ValueError(f"No clips for split '{split}'")
        self.data, self.split, self.lay = data, split, lay
        self.rows, self.labels = m[["offset", "length"]].values, m.label.values
        self.base_len = m.trim_len.values.astype(float)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, key):
        i, rate = key
        o, n = self.rows[i]
        clip = np.asarray(self.data[o:o + n], np.float32)
        if rate is not None and n_hand_frames(out := resample(clip, rate), self.lay) >= MIN_HAND:
            clip = out
        return (*prep_clip(clip, self.lay), int(self.labels[i]))


class BucketSampler(Sampler):
    """Batches of similar-length clips. Train, every epoch: new speed rates, sort by length x small noise,
    random drop of the remainder, shuffled batch order. Val/test: sorted by length, nothing dropped."""

    def __init__(self, base_len, bs, train, seed=0):
        self.L, self.bs, self.train, self.rng = base_len, bs, train, np.random.default_rng(seed)

    def __len__(self):
        return len(self.L) // self.bs if self.train else -(-len(self.L) // self.bs)

    def __iter__(self):
        n, bs, rng = len(self.L), self.bs, self.rng
        if not self.train:
            order = np.argsort(est_len(self.L), kind="stable")
            yield from ([(int(i), None) for i in order[s:s + bs]] for s in range(0, n, bs))
            return
        rate = np.where(rng.random(n) < P_SPEED, rng.uniform(0.6, 1.3, n), np.nan)
        keep = rng.permutation(n)[: n // bs * bs]
        L = est_len(self.L[keep] * np.nan_to_num(rate[keep], nan=1.0)) * np.exp(rng.uniform(-0.1, 0.1, len(keep)))
        batches = keep[np.argsort(L)].reshape(-1, bs)
        rng.shuffle(batches)
        for b in batches:
            yield [(int(i), None if np.isnan(rate[i]) else float(rate[i])) for i in b]


def collate(batch):
    """NaN-pad to a multiple of PAD_TO (NaN padding -> masks come out False)."""
    clips, strides, labels = zip(*batch)
    lengths = torch.tensor([len(c) for c in clips])
    L = min(T_MAX, PAD_TO * math.ceil(lengths.max().item() / PAD_TO))
    raw = torch.full((len(clips), L, *clips[0].shape[1:]), float("nan"))
    for i, c in enumerate(clips):
        raw[i, :len(c)] = c
    return raw, lengths, torch.tensor(strides, dtype=torch.float32), torch.tensor(labels)


def make_loaders(data, meta, lay, batch_size=128, workers=2, seed=0):
    def mk(split):
        ds = SignDataset(data, meta, split, lay)
        kw = dict(persistent_workers=True, prefetch_factor=4) if workers > 0 else {}
        return DataLoader(ds, batch_sampler=BucketSampler(ds.base_len, batch_size, split == "train", seed),
                          collate_fn=collate, num_workers=workers, pin_memory=torch.cuda.is_available(), **kw)
    return mk("train"), mk("val"), mk("test")


# ---------------------------------------------------------------- GPU
@torch.no_grad()
def gpu_augment(raw, lengths, lay):
    """Train only, (B, L, 144, 2). Affine (rotate, shear about (0.375, 0.5), stretch x) in true-aspect space,
    temporal mask, spatial cutout in the raw frame. Keeps the unmasked clip if < MIN_HAND hand frames survive."""
    B, L, dev = *raw.shape[:2], raw.device
    U = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
    coin = lambda p: torch.rand(B, device=dev) < p
    e = lambda v: v[:, None, None]
    one, zero = torch.ones(B, device=dev), torch.zeros(B, device=dev)
    mat = lambda a, b, c, d: torch.stack([torch.stack([a, b], -1), torch.stack([c, d], -1)], -2)
    asp, ctr = torch.tensor([ASPECT, 1.0], device=dev), torch.tensor([0.375, 0.5], device=dev)

    a, k, on_x, s = torch.deg2rad(U(-20, 20)), U(-0.15, 0.15), coin(0.5), torch.exp(U(math.log(0.85), math.log(1.15)))
    M = (mat(s, zero, zero, one) @ mat(one, torch.where(on_x, k, zero), torch.where(on_x, zero, k), one)
         @ mat(a.cos(), -a.sin(), a.sin(), a.cos()))
    aff = (torch.einsum("bij,blpj->blpi", M, raw * asp - ctr) + ctr * torch.stack([s, one], -1)[:, None, None]) / asp
    out = torch.where(e(coin(P_AFFINE))[..., None], aff, raw)

    n, t = lengths.float(), torch.arange(L, device=dev)
    size = torch.round(U(0.1, 0.3) * n).clamp(min=2)
    start = torch.floor(torch.rand(B, device=dev) * (n - size + 1))
    drop = (coin(P_TMASK) & (size < n))[:, None] & (t >= start[:, None]) & (t < (start + size)[:, None])
    b = U(0.2, 0.4)
    x0, y0, x, y = torch.rand(B, device=dev) * (1 - b), torch.rand(B, device=dev) * (1 - b), out[..., 0], out[..., 1]
    cut = e(coin(P_CUTOUT)) & (e(x0) <= x) & (x <= e(x0 + b)) & (e(y0) <= y) & (y <= e(y0 + b))
    masked = out.masked_fill((drop[..., None] | cut)[..., None], float("nan"))

    ok = lambda h: torch.isfinite(masked[:, :, h]).all(-1).all(-1)
    keep = (ok(lay.DOM) | ok(lay.NONDOM)).sum(1) >= MIN_HAND
    return torch.where(e(keep)[..., None], masked, out)


def raw_features(raw, strides, default_scale, lay):
    """(B, L, 144, 2) raw coords (NaN = missing / padding), (B,) strides -> unnormalized
    {dom (B, L, 72), nondom (B, L, 72), face (B, L, 184)} (NaN where undefined) and mask (B, 3, L)."""
    clip = raw * torch.tensor([ASPECT, 1.0], device=raw.device)
    L, ok = clip.shape[1], torch.isfinite(clip).all(-1)
    mask = torch.stack([ok[:, :, lay.DOM].all(-1), ok[:, :, lay.NONDOM].all(-1), ok[:, :, lay.FACE].all(-1)], 1)
    nose = torch.where(clip[:, :, lay.NOSE_P].isnan(), clip[:, :, lay.NOSE_F], clip[:, :, lay.NOSE_P])
    shoulder = (clip[:, :, lay.SH_L] + clip[:, :, lay.SH_R]) / 2
    width = (clip[:, :, lay.EAR_L] - clip[:, :, lay.EAR_R]).norm(dim=-1)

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

    face = ((clip[:, :, lay.FACE] - clip[:, :, lay.NOSE_F:lay.NOSE_F + 1]) / width[..., None, None]).flatten(2)
    return {"dom": hand(lay.DOM, clip[:, :, lay.LH]), "nondom": hand(lay.NONDOM, clip[:, :, lay.RH]),
            "face": face}, mask


def features(raw, strides, norm, lay):
    """raw_features -> z-score -> 0 where masked or NaN. Run in float32. Returns dom, nondom, face, mask."""
    f, mask = raw_features(raw, strides, norm["default_scale"], lay)
    z = [torch.where(mask[:, j, :, None], (f[p] - norm[p][0]) / norm[p][1], 0.0) for j, p in enumerate(PARTS)]
    return (*(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) for x in z), mask)


@torch.no_grad()
def prepare(data, meta, lay, n_stat_clips=3000, seed=0, device="cpu"):
    """Run once. Adds meta['n_hand']; returns norm = {default_scale, part: (mean, std)} fitted on unaugmented
    train clips. Move norm to the GPU with norm_to(norm, device)."""
    c = np.r_[0, np.cumsum(np.isfinite(data[:, lay.RH, 0]) | np.isfinite(data[:, lay.LH, 0]))]
    meta = meta.assign(n_hand=c[(meta.offset + meta.length).values] - c[meta.offset.values])
    ds = SignDataset(data, meta, "train", lay)
    idx = pd.Series(range(len(ds))).sample(min(n_stat_clips, len(ds)), random_state=seed).values
    w = np.concatenate([np.linalg.norm((data[o:o + n, lay.EAR_L] - data[o:o + n, lay.EAR_R]) * [ASPECT, 1], axis=-1)
                        for o, n in ds.rows[idx]])
    norm, acc = {"default_scale": float(np.nanmedian(w))}, {}
    for k in range(0, len(idx), 256):
        raw, _, strides, _ = collate([ds[(int(i), None)] for i in idx[k:k + 256]])
        f, mask = raw_features(raw.to(device), strides.to(device), norm["default_scale"], lay)
        for j, p in enumerate(PARTS):
            x = f[p][mask[:, j]].double()                                              # frames with the part
            fin = x.isfinite()
            x = torch.where(fin, x, 0.0)
            acc[p] = acc.get(p, 0) + torch.stack([fin.sum(0), x.sum(0), (x * x).sum(0)])
    for p, (cnt, s1, s2) in acc.items():
        mean = s1 / cnt
        norm[p] = (mean.float().cpu(), (s2 / cnt - mean ** 2).clamp(min=0).sqrt().clamp(min=1e-6).float().cpu())
    return meta, norm


def norm_to(norm, device):
    return {k: v if k == "default_scale" else tuple(t.to(device) for t in v) for k, v in norm.items()}
