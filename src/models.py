import torch
from torch import nn


class CNNBase(nn.Module):
    def __init__(self, n_frames=64, in_dim=1086):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=in_dim, out_channels=192, kernel_size=17, stride=1, padding=8
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv1d(
                in_channels=192, out_channels=192, kernel_size=17, stride=1, padding=8
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv1d(
                in_channels=192, out_channels=192, kernel_size=17, padding=8, stride=1
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool1d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=192 * (n_frames // 2), out_features=256 * 2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(0.2),
            nn.Linear(in_features=256 * 2, out_features=250),
        )

    def forward(self, x):

        x = x.transpose(1, 2)

        x = self.features(x)
        x = self.classifier(x)
        return x


class CNNEmbedder(nn.Module):
    def __init__(self, in_dim=150):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=in_dim, out_channels=192, kernel_size=5, stride=1, padding=2
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv1d(
                in_channels=192, out_channels=192, kernel_size=5, stride=1, padding=2
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv1d(
                in_channels=192, out_channels=192, kernel_size=5, padding=2, stride=1
            ),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool1d(kernel_size=2),
        )


class CNNTransformer(nn.Module):
    def __init__(self, n_frames=64, in_dim=150):
        super().__init__()

        self.embedder = CNNEmbedder(in_dim)

        self.position = nn.Parameter(torch.randn(1, n_frames // 2, 192) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=192,
            nhead=4,
            dim_feedforward=384,
            dropout=0.2,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(192, 250),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.embedder.features(x)
        x = x.transpose(1, 2)

        time_steps = x.size(1)
        if time_steps > self.position.size(1):
            raise ValueError("something is wrong with the sizes")

        x = x + self.position[:, :time_steps]
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.classifier(x)


class FactorizedBlock(nn.Module):
    """Temporal self-attention within each part, then self-attention across the parts at each time step.

    Input / output: (B, P, T, d).
    """

    def __init__(self, d=192, nhead=4, dim_feedforward=384, dropout=0.2):
        super().__init__()

        def layer():
            return nn.TransformerEncoderLayer(
                d_model=d,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,  # pre-norm: LayerNorm before attention / feed-forward, more stable to train
            )

        self.temporal = layer()  # tokens = T frames of one part
        self.cross_part = layer()  # tokens = P parts at one frame

    def forward(self, x):
        B, P, T, d = x.shape

        x = self.temporal(x.reshape(B * P, T, d)).reshape(B, P, T, d)

        x = x.transpose(1, 2).reshape(B * T, P, d)
        x = self.cross_part(x)
        return x.reshape(B, T, P, d).transpose(1, 2)


class CNNPartTransformer(nn.Module):
    """CNNTransformer with one CNNEmbedder per body part and factorized (temporal + cross-part) attention.

    The input is the same flat (B, n_frames, in_dim) tensor as CNNTransformer; part_dims says how to split the
    last dimension into parts (e.g. left_hand 42, pose 14, right_hand 42 from PopSignDataset.part_dims).
    """

    needs_part_dims = True

    def __init__(self, n_frames=64, in_dim=98, part_dims=(42, 14, 42), n_blocks=1):
        super().__init__()

        if sum(part_dims) != in_dim:
            raise ValueError(f"part_dims {list(part_dims)} sum to {sum(part_dims)}, but in_dim is {in_dim}")
        self.part_dims = list(part_dims)

        self.embedders = nn.ModuleList(CNNEmbedder(dim) for dim in self.part_dims)

        self.position = nn.Parameter(torch.randn(1, 1, n_frames // 2, 192) * 0.02)
        self.part_emb = nn.Parameter(torch.randn(1, len(self.part_dims), 1, 192) * 0.02)

        self.blocks = nn.ModuleList(self.make_block() for _ in range(n_blocks))
        self.final_norm = nn.LayerNorm(192)  # pre-norm blocks leave the output unnormalized

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(192, 250),
        )

    def make_block(self):
        return FactorizedBlock(d=192)

    def forward(self, x):
        parts = torch.split(x, self.part_dims, dim=-1)  # P tensors of (B, T, part_dim)

        # separate CNN per part: (B, T, part_dim) -> (B, T // 2, 192), stacked to (B, P, T // 2, 192)
        x = torch.stack(
            [
                embedder.features(part.transpose(1, 2)).transpose(1, 2)
                for embedder, part in zip(self.embedders, parts)
            ],
            dim=1,
        )

        time_steps = x.size(2)
        if time_steps > self.position.size(2):
            raise ValueError("something is wrong with the sizes")

        x = x + self.position[:, :, :time_steps] + self.part_emb

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        x = x.mean(dim=(1, 2))  # average over parts and time
        return self.classifier(x)


class CrossPartBlock(nn.Module):
    """Temporal self-attention within each part, then true cross-attention between parts.

    In the cross step each part p is updated with its own attention module: queries come from part p's tokens,
    keys / values from the tokens of all the *other* parts at all time steps. So the left hand at frame 5 can
    look directly at the right hand at frame 20. All parts are updated from the same input (no part sees
    another part's already-updated tokens). Then a feed-forward layer. Pre-norm throughout.

    Input / output: (B, P, T, d).
    """

    def __init__(self, n_parts, d=192, nhead=4, dim_feedforward=384, dropout=0.2):
        super().__init__()

        self.temporal = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        # one cross-attention module (and query norm) per part: each part asks its own questions
        self.norm_q = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_parts))
        self.norm_kv = nn.LayerNorm(d)
        self.cross = nn.ModuleList(
            nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True) for _ in range(n_parts)
        )
        self.cross_drop = nn.Dropout(dropout)

        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        B, P, T, d = x.shape

        x = self.temporal(x.reshape(B * P, T, d)).reshape(B, P, T, d)

        kv_all = self.norm_kv(x)
        updated = []
        for p in range(P):
            q = self.norm_q[p](x[:, p])  # (B, T, d): this part
            others = [i for i in range(P) if i != p]
            kv = kv_all[:, others].reshape(B, (P - 1) * T, d)  # (B, (P-1)*T, d): every other part, every frame
            y, _ = self.cross[p](q, kv, kv, need_weights=False)
            updated.append(x[:, p] + self.cross_drop(y))
        x = torch.stack(updated, dim=1)

        return x + self.ff(self.norm_ff(x))


class CNNCrossTransformer(CNNPartTransformer):
    """CNNPartTransformer with CrossPartBlock: real cross-attention (Q from one part, K/V from the others)
    instead of self-attention over the P part tokens at each frame. Same input, embedders, and readout."""

    def make_block(self):
        return CrossPartBlock(n_parts=len(self.part_dims), d=192)
