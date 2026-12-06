import torch
from torch import Tensor, nn


class TemporalEncoder(nn.Module):
    """Project tokens, add learned positions, and summarize a historical window."""

    def __init__(self, token_width: int, token_count: int, dropout: float,
                 width=32, heads=4, layers=2, hidden=64):
        super().__init__()
        self.projection = nn.Linear(token_width, width)
        self.position = nn.Parameter(torch.empty(token_count, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=width, nhead=heads, dim_feedforward=hidden,
                dropout=dropout, batch_first=True,
            )
            for _ in range(layers)
        ])

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = self.projection(tokens) + self.position
        return self.blocks(hidden).mean(dim=1)


class VolatilityHead(nn.Module):
    def __init__(self, input_width: int, ticker_count: int):
        super().__init__()
        self.ticker_embedding = nn.Embedding(ticker_count, 4)
        self.regression = nn.Sequential(
            nn.Linear(input_width + 4, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus(),
        )

    def forward(self, summary: Tensor, ticker: Tensor) -> Tensor:
        features = torch.cat([summary, self.ticker_embedding(ticker)], dim=-1)
        return self.regression(features).squeeze(-1)


def check_window(x: Tensor, lookback: int) -> None:
    if x.ndim != 3 or x.shape[1:] != (lookback, 3):
        raise ValueError(f"Expected [batch, {lookback}, 3], got {tuple(x.shape)}")


class DailyTransformer(nn.Module):
    """Each trading day contributes one token containing all three features."""

    def __init__(self, lookback: int = 20, ticker_count: int = 10, dropout: float = 0.1,
                 *, width=32, heads=4, layers=2, hidden=64):
        super().__init__()
        if lookback < 1:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self.encoder = TemporalEncoder(3, lookback, dropout, width, heads, layers, hidden)
        self.head = VolatilityHead(width, ticker_count)

    def forward(self, x: Tensor, ticker: Tensor) -> Tensor:
        check_window(x, self.lookback)
        return self.head(self.encoder(x), ticker)


class TokenBlock(nn.Module):
    """Keep the encoder's post-norm feed-forward path and skip token mixing."""

    def __init__(self, layer):
        super().__init__()
        self.norm1 = layer.norm1
        self.feed_forward = nn.Sequential(layer.linear1, nn.ReLU(), layer.dropout,
                                          layer.linear2, layer.dropout2)
        self.norm2 = layer.norm2

    def forward(self, x):
        x = self.norm1(x)
        return self.norm2(x + self.feed_forward(x))


class PatchTransformer(nn.Module):
    """Encode non-overlapping patches independently per feature."""

    def __init__(self, lookback: int = 20, ticker_count: int = 10, dropout: float = 0.1,
                 *, patch_size: int = 5, attention: bool = True,
                 width=32, heads=4, layers=2, hidden=64):
        super().__init__()
        if patch_size < 1 or lookback < 1 or lookback % patch_size:
            raise ValueError("lookback must be a positive multiple of patch_size")
        self.lookback = lookback
        self.patch_size = patch_size
        self.encoder = TemporalEncoder(patch_size, lookback // patch_size, dropout, width, heads, layers, hidden)
        self.head = VolatilityHead(3 * width, ticker_count)
        if not attention:
            self.encoder.blocks = nn.Sequential(*(TokenBlock(layer) for layer in self.encoder.blocks))

    def forward(self, x: Tensor, ticker: Tensor) -> Tensor:
        check_window(x, self.lookback)
        # [batch, features, patches, days]. Each feature uses the same encoder.
        patches = x.transpose(1, 2).unfold(dimension=2, size=self.patch_size, step=self.patch_size)
        channel_summaries = self.encoder(patches.flatten(0, 1))
        return self.head(channel_summaries.reshape(x.shape[0], 3 * channel_summaries.shape[-1]), ticker)
