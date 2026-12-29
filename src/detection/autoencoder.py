import torch
import torch.nn as nn


class Autoencoder(nn.Module):

    def __init__(self, input_dim, latent_dim=8):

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
        reconstructed = self.decoder(encoded)

        return reconstructed


@torch.no_grad()
def reconstruction_scores(
    model, X, device, batch_size=1024
):

    model.eval()

    scores = []

    for start in range(0, len(X), batch_size):

        batch = torch.as_tensor(
            X[start:start + batch_size],
            dtype=torch.float32,
            device=device
        )

        reconstructed = model(batch)

        errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=1
        )

        scores.append(errors.cpu())

    return torch.cat(scores).numpy()
