"""PointNet-style streamline classifier.

Streamlines have no inherent direction, so the model is made invariant to point
order reversal by construction. Each point carries its coordinates plus its
symmetric position along the curve, ``|t - 0.5|`` (0 at the midpoint, 0.5 at
either endpoint); pooling over points is symmetric. Reversing a streamline
therefore yields exactly the same logits.
"""

import torch
from torch import nn

COORD_SCALE = 100.0  # mm -> roughly unit range for brain-sized coordinates


class PointNetClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        widths: tuple[int, ...] = (64, 128, 256, 512),
        head: tuple[int, ...] = (512, 256),
        dropout: float = 0.3,
    ):
        super().__init__()
        layers, in_ch = [], 4  # x, y, z, |t - 0.5|
        for width in widths:
            layers += [nn.Conv1d(in_ch, width, 1), nn.BatchNorm1d(width), nn.ReLU()]
            in_ch = width
        self.point_mlp = nn.Sequential(*layers)

        mlp, in_f = [], 2 * in_ch  # max- and mean-pooled features
        for width in head:
            mlp += [nn.Linear(in_f, width), nn.BatchNorm1d(width), nn.ReLU()]
            mlp += [nn.Dropout(dropout)]
            in_f = width
        self.head = nn.Sequential(*mlp)
        self.classifier = nn.Linear(in_f, num_classes)

    @staticmethod
    def point_features(points: torch.Tensor) -> torch.Tensor:
        """(B, N, 3) centered mm -> (B, 4, N) network input."""
        b, n, _ = points.shape
        t = torch.linspace(0, 1, n, device=points.device, dtype=points.dtype)
        pos = (t - 0.5).abs().expand(b, n).unsqueeze(-1)
        return torch.cat([points / COORD_SCALE, pos], dim=-1).transpose(1, 2)

    def embed(self, points: torch.Tensor) -> torch.Tensor:
        feats = self.point_mlp(self.point_features(points))
        pooled = torch.cat([feats.max(dim=2).values, feats.mean(dim=2)], dim=1)
        return self.head(pooled)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(points))
