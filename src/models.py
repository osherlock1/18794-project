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
    def __init__(self, n_frames=64, in_dim=150, pooling="mean"):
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

        if pooling not in {"mean", "max", "attention"}:
            raise ValueError("pooling must be mean, max, or attention")
        self.pooling = pooling
        self.pool_score = nn.Linear(192, 1, bias=False) if pooling == "attention" else None

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.embedder.features(x)
        x = x.transpose(1, 2)

        time_steps = x.size(1)
        if time_steps > self.position.size(1):
            raise ValueError("something is wrong with the sizes")

        x = x + self.position[:, :time_steps]
        x = self.encoder(x)
        if self.pooling == "max":
            x = x.amax(dim=1)
        elif self.pooling == "attention":
            weights = self.pool_score(x).softmax(dim=1)
            x = (x * weights).sum(dim=1)
        else:
            x = x.mean(dim=1)
        return self.classifier(x)
