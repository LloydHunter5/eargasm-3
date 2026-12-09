from torch import log_softmax, nn
import downsample_network
import torch
import vector_quantizer
import transformer_network

class Eargasm3(nn.Module):
    def __init__(self, vocab_size=28, dropout=0) -> None:
        super().__init__()
        self.vocab_size=vocab_size
        self.dropout=dropout
        self.downsample = downsample_network.DownsamplingNetwork()
        self.transformer = transformer_network.TransformerEncoder(embed_size=32, num_layers=6, num_heads=4, max_seq_length=10000, dropout=dropout)
        self.vector_quant = vector_quantizer.ResidualVectorQuantizer()
        self.output_layer = nn.Linear(32,vocab_size)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1) # for downsampling network

        x = self.downsample(x)
        x = self.transformer(x)
        x, vq_loss = self.vector_quant(x)

        x = self.output_layer(x)
        log_prob = log_softmax(x, dim=-1)

        return log_prob, vq_loss

    def save(self, path):
        torch.save({"model": self.state_dict(), "vocab_size": self.vocab_size, "dropout": self.dropout}, path)

    @staticmethod
    def load(path):
        data = torch.load(path)
        model = Eargasm3(vocab_size=data["vocab_size"], dropout=data["dropout"])
        model.load_state_dict(data["model"])
        return model
