import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        self.output = nn.Linear(
            hidden_dim,
            input_dim
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_hidden = output[:, -1, :]

        return self.output(last_hidden)


@torch.no_grad()
def forecast_scores(model, loader, device):

    model.eval()

    scores = []

    for sequences, targets in loader:

        sequences = sequences.to(device)
        targets = targets.to(device)

        predictions = model(sequences)

        errors = torch.mean(
            (predictions - targets) ** 2,
            dim=1
        )

        scores.append(errors.cpu())

    return torch.cat(scores).numpy()
