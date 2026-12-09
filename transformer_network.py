import torch
import torch.nn as nn
import numpy as np


# Encodes positional data using sin & cos as described in the Attention is All You Need paper
class SinusoidalEncoder(nn.Module):
    def __init__(self, embed_size, max_sequence_length=100000):
        super().__init__()

        position = torch.arange(0, max_sequence_length).unsqueeze(1)
        # pos / 10000^{2i/d_model}
        div_term = torch.exp(torch.arange(0, embed_size, 2) * (np.log(max_sequence_length) / embed_size))
        
        pe = torch.zeros(max_sequence_length, embed_size)
        # even terms
        pe[:,::2] = torch.sin(position / div_term)
        # odd terms
        pe[:,1::2] = torch.cos(position / div_term)

        # done so that the embedding isn't considered by gradient calculations
        self.register_buffer("positional_embedding", pe)

    # takes a sequence and attatches its positional embedding to the end
    def forward(self, x):
        seq_len = x.size(1)
        return x + self.positional_embedding[:seq_len, :] # type: ignore


class FeedForward(nn.Module):
    def __init__(self, embed_size, dropout=0.2):
        super().__init__()
        hl_size = embed_size * 4
        self.model = nn.Sequential(
            nn.Linear(embed_size, hl_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hl_size, embed_size)
        )
    def forward(self, x):
        return self.model(x)


# One full attention layer, with feed forward, as described by the Attention is All You Need paper
class AttentionModule(nn.Module):
    # This will use a multi-head attention structure with params we give it
    def __init__(self, embed_size, num_heads, dropout=0.2):
        super().__init__()
        # this could be replaced with our own MultiheadAttention implementation, but leaving this as-is for now
        self.attn = nn.MultiheadAttention(embed_size, num_heads, dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.ff_dropout = nn.Dropout(dropout)
        self.feed_forward = FeedForward(embed_size, dropout)
        self.attn_norm = nn.LayerNorm(embed_size)
        self.ff_norm = nn.LayerNorm(embed_size)

    def forward(self, x):
        attn_out, _ = self.attn(query=x, key=x, value=x, need_weights=False)
        attn_norm = self.attn_norm(self.attn_dropout(attn_out) + x)
        ff_out = self.feed_forward(attn_norm)
        ff_norm = self.ff_norm(self.ff_dropout(ff_out) + attn_norm)
        return ff_norm


class TransformerEncoder(nn.Module):
    # This combines the feed-forward and self attention modules into one step
        
    def __init__(self, embed_size, num_heads, num_layers, dropout, max_seq_length=10000):
        super().__init__()

        self.positional_encoder = SinusoidalEncoder(embed_size, max_seq_length)
        self.attn_layers = nn.ModuleList(
            [AttentionModule(embed_size, num_heads) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        x = self.positional_encoder(x)
        x = self.dropout(x)
        for layer in self.attn_layers:
            x = layer(x)
        return x
