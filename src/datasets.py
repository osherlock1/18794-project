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
    (NaN -> 0). Sequential reads are fast even on network storage like /kaggle/input, where per-clip random
    reads from a memory map are very slow."""
    key = (str(path), tuple(int(i) for i in idx))
    if key not in _SELECTED_CACHE:
        start_time = time.perf_counter()
        src = np.load(path, mmap_mode="r")
        out = np.empty((len(src), len(idx), 2), dtype=np.float32)
        for start in range(0, len(src), chunk):
            block = np.asarray(src[start : start + chunk])[:, idx]
            out[start : start + chunk] = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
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
    ):
        data_dir = Path(data_dir)

        meta = pd.read_csv(data_dir / "meta.csv")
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
            available = json.load(f)["groups"]
        unknown = [g for g in groups if g not in available]
        if unknown:
            raise ValueError(f"Unknown landmark groups {unknown}; available: {list(available)}")
        self.idx = np.concatenate([np.arange(*available[g]) for g in groups])
        self.part_dims = [len(np.arange(*available[g])) * 2 for g in groups]  # features per group, in order

        self.data = _load_selected(data_dir / "landmarks.npy", self.idx)

        self.n_frames = n_frames
        self.n_features = len(self.idx) * 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        o, n = self.offsets[index], self.lengths[index]

        clip = self.data[o : o + n]  # already only the selected landmarks, NaN already 0
        clip = resize_sequence(clip, self.n_frames).reshape(self.n_frames, -1)

        label = torch.tensor(int(self.labels[index]), dtype=torch.long)

        return torch.from_numpy(clip), label
