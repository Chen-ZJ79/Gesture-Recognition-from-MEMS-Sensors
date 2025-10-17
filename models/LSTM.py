import torch.nn as nn


class ClassicLSTM(nn.Module):
    """Classic LSTM model architecture
    Args:
        n_feat (int): Input feature dimension (sensor channel count)
        n_cls (int): Number of classification categories
        hidden_size (int): Hidden layer dimension, default 128
        num_layers (int): Number of LSTM stacked layers, default 2
        dropout (float): Dropout probability, default 0.5
    """

    def __init__(self, n_feat, n_cls, hidden_size=128, num_layers=2, dropout=0.5):
        super(ClassicLSTM, self).__init__()

        # LSTM module
        self.lstm = nn.LSTM(
            input_size=n_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,  # Maintain consistent dimension order with original model
            dropout=dropout if num_layers > 1 else 0  # Enable dropout for multiple layers
        )

        # Classification module
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, n_cls)
        )

    def forward(self, x):
        """Forward pass
        Input shape: [batch_size, n_feat, seq_len]
        Output shape: [batch_size, n_cls]
        """
        # Dimension conversion [batch, feat, seq] => [seq, batch, feat]
        x = x.permute(2, 0, 1)

        # LSTM processing
        outputs, (h_n, c_n) = self.lstm(x)  # outputs: [seq_len, batch, hidden_size]

        # Take output from last time step
        last_output = outputs[-1]  # [batch, hidden_size]

        # Classification
        return self.classifier(last_output)


if __name__ == "__main__":
    # Model validation
    model = ClassicLSTM(
        n_feat=6,  # Input feature count (e.g., accelerometer x/y/z + gyroscope x/y/z)
        n_cls=6,  # Output class count
        hidden_size=128,
        num_layers=2
    )

    # Parameter statistics
    print(f"Trainable parameter count: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    """
    Output example:
    Trainable parameter count: 138,758
    """
