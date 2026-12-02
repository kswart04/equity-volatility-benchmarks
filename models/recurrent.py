"""Stacked recurrent models for five-day volatility forecasting."""

from torch import Tensor, nn

from .volatility import VolatilityHead, check_window


class LSTMModel(nn.Module):
    """Summarize the historical window with a two-layer LSTM."""

    def __init__(self, lookback: int = 20, ticker_count: int = 10, dropout: float = 0.1):
        super().__init__()
        if lookback < 1:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self.lstm1 = nn.LSTM(3, 64, batch_first=True)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = VolatilityHead(32, ticker_count)

    def forward(self, x: Tensor, ticker: Tensor) -> Tensor:
        check_window(x, self.lookback)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(self.dropout(x))
        return self.head(self.dropout(x[:, -1, :]), ticker)


class GRUModel(nn.Module):
    """Summarize the historical window with a two-layer GRU."""

    def __init__(self, lookback: int = 20, ticker_count: int = 10, dropout: float = 0.1):
        super().__init__()
        if lookback < 1:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self.gru1 = nn.GRU(3, 64, batch_first=True)
        self.gru2 = nn.GRU(64, 32, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = VolatilityHead(32, ticker_count)

    def forward(self, x: Tensor, ticker: Tensor) -> Tensor:
        check_window(x, self.lookback)
        x, _ = self.gru1(x)
        x, _ = self.gru2(self.dropout(x))
        return self.head(self.dropout(x[:, -1, :]), ticker)
