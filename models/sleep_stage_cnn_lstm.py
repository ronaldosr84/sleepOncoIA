import torch
import torch.nn as nn
import torch.nn.functional as F


class SleepStageCNNLSTM(nn.Module):
    """
    CNN-LSTM model for sleep stage classification using wearable signals.

    Input:
        x: tensor of shape (batch_size, seq_len, num_features)
           num_features = 5 (HR, HRV, SpO2, temperature, movement)
    Output:
        logits/probabilities of shape (batch_size, num_classes)
           num_classes = 4 (Wake, REM, N1, N2/N3)
    """

    def __init__(
        self,
        num_features=5,
        num_classes=4,
        cnn_channels=[64, 128],
        kernel_size=3,
        lstm_hidden_size=128,
        lstm_num_layers=2,
        dropout=0.5,
        bidirectional=True,
    ):
        super(SleepStageCNNLSTM, self).__init__()

        self.num_features = num_features
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers

        # ---- CNN feature extractor ----
        conv_layers = []
        in_channels = num_features
        for out_channels in cnn_channels:
            conv_layers.extend([
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2),
            ])
            in_channels = out_channels
        self.conv_layers = nn.Sequential(*conv_layers)
        self.cnn_out_channels = cnn_channels[-1]

        # ---- LSTM temporal modeling ----
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # ---- Classifier ----
        lstm_output_dim = lstm_hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, lstm_output_dim // 2),
            nn.BatchNorm1d(lstm_output_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim // 2, num_classes),
        )

    def forward(self, x):
        # x: (batch_size, seq_len, num_features)
        batch_size, seq_len, _ = x.size()

        # Permute for CNN: (batch, features, seq_len)
        x = x.permute(0, 2, 1)
        cnn_features = self.conv_layers(x)  # (batch, cnn_out_channels, seq_len)

        # Permute back for LSTM: (batch, seq_len, cnn_out_channels)
        cnn_features = cnn_features.permute(0, 2, 1)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(cnn_features)
        # lstm_out: (batch, seq_len, lstm_output_dim)

        # Use last time step output
        last_step = lstm_out[:, -1, :]  # (batch, lstm_output_dim)

        # Classification
        logits = self.classifier(last_step)  # (batch, num_classes)
        probabilities = F.softmax(logits, dim=1)

        return probabilities

    def predict(self, x):
        """Return predicted class indices."""
        self.eval()
        with torch.no_grad():
            probs = self.forward(x)
        return torch.argmax(probs, dim=1)


def get_model_summary(model, input_shape=(1, 300, 5), device="cpu"):
    """Print a simple model summary."""
    model = model.to(device)
    dummy_input = torch.randn(input_shape).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model: {model.__class__.__name__}")
    print(f"Input shape: {input_shape}")
    print(f"Output classes: {model.num_classes}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    with torch.no_grad():
        output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Output sample (probabilities): {output[0].cpu().numpy()}")


if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SleepStageCNNLSTM(
        num_features=5,
        num_classes=4,
        cnn_channels=[64, 128],
        kernel_size=3,
        lstm_hidden_size=128,
        lstm_num_layers=2,
        dropout=0.5,
        bidirectional=True,
    )
    get_model_summary(model, input_shape=(4, 300, 5), device=device)