import torch
import torch.nn as nn


class Autoencoder(nn.Module):

    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()

        h1, h2 = hidden_dims

        # Encoder: nén dữ liệu
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, latent_dim)
        )

        # Decoder: tái tạo dữ liệu
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)

        return x_hat

