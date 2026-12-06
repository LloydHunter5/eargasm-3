import torch
from torch import nn

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.commitment_cost = commitment_cost

        self.embedding: nn.Embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.loss = nn.MSELoss()
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, x):
        distances = torch.cdist(x, self.embedding.weight)
        encoding_indices = torch.argmin(distances, dim=1)
        quantized = self.embedding(encoding_indices)

        q_latent_loss = self.loss(quantized + x.detach())
        e_latent_loss = self.loss(quantized, x)

        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        quantized = x + (quantized - x).detatch()

        return quantized, loss

class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_codebooks=4, codebook_size=1024, embedding_dim=32, commitment_cost=0.25):
        super().__init__()
        self.codebooks = nn.ModuleList([
            VectorQuantizer(codebook_size, embedding_dim, commitment_cost) for _ in range(num_codebooks)
        ])

    def forward(self, x):
        out = torch.zeros_like(x)
        out_loss = 0

        for codebook in self.codebooks:
            quantized, loss = codebook(x)
            out += quantized
            x -= quantized
            out_loss += loss

        return out, out_loss
