import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data import resize_sequence


class ASLDataset(Dataset):
    def __init__(self, data_dir, sequence_file_name: str = "sequences.npy"):
        data_dir = Path(data_dir)

        self.sequences = np.load(data_dir / sequence_file_name, mmap_mode="r")
        self.labels = np.load(data_dir / "labels.npy", mmap_mode="r")

        if len(self.sequences) != len(self.labels):
            raise ValueError(
                f"Sequence length {len(self.sequences)} and labels length {len(self.labels)} are no equal."
            )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sequence = torch.from_numpy(self.sequences[index].copy()).float()

        sequence = np.nan_to_num(
            sequence,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        label = torch.tensor(
            int(self.labels[index]),
            dtype=torch.long,
        )

        return sequence, label


_SELECTED_CACHE = {}  # shared by the train/val/test datasets, so landmarks.npy is read only once


def _load_selected(path, idx, chunk=500_000):
    """Read landmarks.npy front to back in chunks into RAM, keeping only the landmark columns in idx
    without filling missing values. Sequential reads are fast even on network storage like /kaggle/input, where per-clip random
    reads from a memory map are very slow."""
    key = (str(path), tuple(int(i) for i in idx))
    if key not in _SELECTED_CACHE:
        start_time = time.perf_counter()
        src = np.load(path, mmap_mode="r")
        out = np.empty((len(src), len(idx), 2), dtype=np.float32)
        for start in range(0, len(src), chunk):
            block = np.asarray(src[start : start + chunk])[:, idx]
            out[start : start + chunk] = block
        _SELECTED_CACHE[key] = out
        print(
            f"Loaded {path} -> {out.shape} ({out.nbytes / 1e9:.1f} GB in RAM) "
            f"in {time.perf_counter() - start_time:.0f}s",
            flush=True,
        )
    return _SELECTED_CACHE[key]


class PopSignDataset(Dataset):
    """Clips from popsign_extract.py build output (landmarks.npy, meta.csv, selected_landmarks.json).

    The chosen landmark groups are loaded into RAM once (shared across splits). Each clip is then sliced out and
    resampled to n_frames, so items have the same (n_frames, n_features) shape as ASLDataset. Splits come from
    meta.csv (by signer).
    """

    def __init__(
        self,
        data_dir,
        split: str,
        n_frames: int,
        groups=("left_hand", "pose", "right_hand"),
        min_hand_frames: int = 5,
        motion: str = "none",
        alignment: bool = False,
    ):
        data_dir = Path(data_dir).resolve()

        meta = pd.read_csv(data_dir / "meta.csv")
        required = {"split", "label", "hand_frames", "offset", "length"}
        if missing := required - set(meta.columns):
            raise ValueError(
                f"{data_dir} is missing PopSign metadata columns {sorted(missing)}. "
                "Use tait3r/popsign-asl-landmarks (47 Signers)."
            )
        meta = meta[
            (meta["split"] == split)
            & (meta["label"] >= 0)
            & (meta["hand_frames"] >= min_hand_frames)
        ]
        if len(meta) == 0:
            raise ValueError(f"No clips for split '{split}' in {data_dir / 'meta.csv'}")

        self.offsets = meta["offset"].to_numpy()
        self.lengths = meta["length"].to_numpy()
        self.labels = meta["label"].to_numpy()

        with open(data_dir / "selected_landmarks.json", "r") as f:
            layout = json.load(f)
        available = layout["groups"]
        unknown = [g for g in groups if g not in available]
        if unknown:
            raise ValueError(f"Unknown landmark groups {unknown}; available: {list(available)}")
        self.idx = np.concatenate([np.arange(*available[g]) for g in groups])

        if motion not in {"none", "velocity", "zero"}:
            raise ValueError("motion must be none, velocity, or zero")
        self.motion = motion
        self.shoulders = None
        if alignment:
            # PopSign pose starts with MediaPipe IDs 0 (nose), 11 and 12 (shoulders).
            pose_start, pose_end = available["pose"]
            pose = layout["selected"][pose_start:pose_end]
            anchors = [pose_start + pose.index(489 + i) for i in (11, 12)]
            extra = np.array([i for i in anchors if i not in self.idx], dtype=self.idx.dtype)
            load_idx = np.concatenate([self.idx, extra])
            self.shoulders = [load_idx.tolist().index(i) for i in anchors]
        else:
            load_idx = self.idx
        self.data = _load_selected(data_dir / "landmarks.npy", load_idx)

        self.n_frames = n_frames
        self.n_features = len(self.idx) * 2 * (1 if motion == "none" else 2)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        o, n = self.offsets[index], self.lengths[index]

        raw = self.data[o : o + n]
        clip = resize_sequence(raw[:, :len(self.idx)], self.n_frames)
        if self.shoulders is not None:
            shoulders = raw[:, self.shoulders]
            valid = np.isfinite(shoulders).all(axis=(1, 2))
            pairs = shoulders[valid]
            if len(pairs):
                scale = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=-1).mean()
                if np.isfinite(scale) and scale > 1e-6:
                    clip = (clip - pairs.mean(axis=(0, 1))) / scale
        positions = clip.reshape(self.n_frames, -1)
        if self.motion != "none":
            velocity = np.zeros_like(positions)
            if self.motion == "velocity":
                # Differences per stored frame, with zero for repeated or missing observations.
                indices = np.rint(np.linspace(0, n - 1, self.n_frames)).astype(int)
                steps = np.diff(indices)[:, None]
                np.divide(np.diff(positions, axis=0), steps, out=velocity[1:], where=steps > 0)
            positions = np.concatenate((positions, velocity), axis=-1)
        clip = np.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)

        label = torch.tensor(int(self.labels[index]), dtype=torch.long)

        return torch.from_numpy(clip), label
