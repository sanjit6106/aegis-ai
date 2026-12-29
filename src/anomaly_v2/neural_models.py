import torch
import torch.nn as nn


class AutoencoderV2(nn.Module):

    def __init__(
        self,
        input_dim=38,
        latent_dim=8
    ):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 64),

            nn.ReLU(),

            nn.Linear(64, 32),

            nn.ReLU(),

            nn.Linear(32, latent_dim)
        )

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, 32),

            nn.ReLU(),

            nn.Linear(32, 64),

            nn.ReLU(),

            nn.Linear(64, input_dim)
        )

    def forward(self, x):

        encoded = self.encoder(x)

        return self.decoder(encoded)


class LSTMDetectorV2(nn.Module):

    def __init__(
        self,
        input_dim=38,
        hidden_dim=32,
        num_layers=1
    ):

        super().__init__()

        self.lstm = nn.LSTM(

            input_size=input_dim,

            hidden_size=hidden_dim,

            num_layers=num_layers,

            batch_first=True
        )

        self.output = nn.Linear(

            hidden_dim,

            input_dim
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        return self.output(
            output[:, -1, :]
        )


def get_device():

    if torch.backends.mps.is_available():

        return torch.device("mps")

    if torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")
