import torch
import torch.nn as nn
import numpy as np


class SinusoidalEncoder(nn.Module):
    def __init__(self, embed_size, max_sequence_length=10000):
        super.__init__()

        position = np.arrange(0, max_sequence_length).unsqueeze(1)
        # pos / 10000^{2i/d_model}
        div_term = np.exp(np.arrange(0, embed_size, 2) * (np.log(10000.0) / embed_size)
        
        pe = np.zeros(max_sequence_length, embed_size)
        # even terms
        pe[:,::2] = np.sin(position / div_term)
        # odd terms
        pe[:,1::2] = np.cos(position / div_term)
        self.register_buffer("positional_embedding", pe)

    # takes a sequence and attatches its positional embedding to the end
    def forward(self, x):
        seq_len = x.size(1)
        return x + self.positional_embedding[:seq_len, :]

