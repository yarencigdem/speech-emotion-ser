import torch
import torch.nn as nn


class LSTMEmotionClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 40,      # MFCC sayısı
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 6,
        bidirectional: bool = True,   # Varsayılan: Çift yönlü (bidirectional)
        dropout: float = 0.2
    ):
        super().__init__()

        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        directions = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * directions, num_classes)

    def forward(self, x):
        """
        x boyutu: (batch_size, time_steps, input_dim)
        """
        out, (h_n, c_n) = self.lstm(x)      # out: (batch, time, hidden*directions)
        last_hidden = out[:, -1, :]         # son zaman adımı
        logits = self.fc(last_hidden)       # (batch, num_classes)
        return logits


class GRUEmotionClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 40,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 6,
        bidirectional: bool = True,   # Varsayılan: Çift yönlü
        dropout: float = 0.2
    ):
        super().__init__()

        self.bidirectional = bidirectional

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        directions = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * directions, num_classes)

    def forward(self, x):
        """
        x boyutu: (batch_size, time_steps, input_dim)
        """
        out, h_n = self.gru(x)              # out: (batch, time, hidden*directions)
        last_hidden = out[:, -1, :]         # son zaman adımı
        logits = self.fc(last_hidden)       # (batch, num_classes)
        return logits
