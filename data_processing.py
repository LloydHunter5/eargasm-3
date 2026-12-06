import torchaudio
import torch

def load_libre_speach(train_size=0.8):
    dataset = torchaudio.datasets.LIBRISPEECH("data",download=True)
    train_size = int(0.8 * len(dataset))
    return torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

t, v = load_libre_speach()
print(t)
