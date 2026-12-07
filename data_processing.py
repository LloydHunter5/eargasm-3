from torch.nn.utils.rnn import pad_sequence
import torchaudio
import torch
from torch import nn

from tokenizer import Tokenizer

SAMPLE_RATE = 1600

def load_libre_speach(train_size=0.8):
    dataset = torchaudio.datasets.LIBRISPEECH("data",download=True)
    train_size = int(0.8 * len(dataset))
    return torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

def collate(data, tokenizer: Tokenizer):
    waveforms = []
    transcripts = []

    for waveform,sample_rate, transcript, speaker_id, chapter_id, utterance_id in data:
        # convert to mono
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)

        # convert sample rate
        if sample_rate != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sample_rate,SAMPLE_RATE)(waveform.unsqueeze(0)).squeeze(0)

        waveform.append(waveform)
        transcripts.append(tokenizer.tokenize(transcript))

    waveforms = nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0)
    transcripts = nn.utils.rnn.pad_sequence(transcripts, batch_first=True, padding_value=tokenizer.char_to_token[''])
