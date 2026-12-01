import json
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


class PopSignDataset(Dataset):
    """Clips from popsign_extract.py build output (landmarks.npy, meta.csv, selected_landmarks.json).

    Each clip is sliced out of landmarks.npy, reduced to the chosen landmark groups and resampled to n_frames,
    so items have the same (n_frames, n_features) shape as ASLDataset. Splits come from meta.csv (by signer).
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

        self.data = np.load(data_dir / "landmarks.npy", mmap_mode="r")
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

        self.n_frames = n_frames
        self.n_features = len(self.idx) * 2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        o, n = self.offsets[index], self.lengths[index]

        clip = np.asarray(self.data[o : o + n], dtype=np.float32)[:, self.idx]
        clip = resize_sequence(clip, self.n_frames).reshape(self.n_frames, -1)
        clip = np.nan_to_num(clip, nan=0.0, posinf=0.0, neginf=0.0)

        label = torch.tensor(int(self.labels[index]), dtype=torch.long)

        return torch.from_numpy(clip), label
