import torch
from torch import nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.commitment_cost = commitment_cost

        self.embedding: nn.Embedding = nn.Embedding(num_embeddings, embedding_dim)
        #self.loss = nn.MSELoss()
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, x):
        waveform, time, dim = x.shape
        flat_x = x.reshape(waveform * time, dim)

        distances = torch.cdist(flat_x, self.embedding.weight, p=2)
        encoding_indices = torch.argmin(distances, dim=1)
        quantized = self.embedding(encoding_indices).view(waveform, time, dim)

        q_latent_loss = F.mse_loss(quantized, x.detach())
        e_latent_loss = F.mse_loss(quantized.detach(), x)

        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        quantized = x + (quantized - x).detach()

        return quantized, loss

class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_codebooks=4, codebook_size=1024, embedding_dim=32, commitment_cost=0.25):
        super().__init__()
        self.codebooks = nn.ModuleList([
            VectorQuantizer(codebook_size, embedding_dim, commitment_cost) for _ in range(num_codebooks)
        ])

    def forward(self, x):
        residual = x
        out = torch.zeros_like(x)
        out_loss = 0

        for codebook in self.codebooks:
            quantized, loss = codebook(residual)
            out += quantized
            residual = residual - quantized # DO NOT replace this with a -= it will not work!
            out_loss += loss

        return out, out_loss
