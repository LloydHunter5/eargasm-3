import torchaudio
import torch
from torch import nn
import torch.nn.functional as F

from tokenizer import Tokenizer

SAMPLE_RATE = 16000

def load_libre_speach(train_size=0.8):
    dataset = torchaudio.datasets.LIBRISPEECH("data",download=True)
    train_size = int(0.001 * len(dataset))
    print(train_size)
    return torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

class DataProcessor:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer: Tokenizer = tokenizer

    def collate(self, data):
        waveforms = []
        transcripts = []

        for waveform, sample_rate, transcript, speaker_id, chapter_id, utterance_id in data:
            # convert to mono
            waveform = waveform.squeeze()
            if waveform.dim() > 1:
                waveform = waveform[0]#waveform.mean(dim=0)

            # convert sample rate
            if sample_rate != SAMPLE_RATE:
                waveform = torchaudio.transforms.Resample(sample_rate,SAMPLE_RATE)(waveform)

            waveforms.append(waveform)
            transcripts.append(self.tokenizer.tokenize(transcript))

        waveforms = nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0)
        transcripts = nn.utils.rnn.pad_sequence(transcripts, batch_first=True, padding_value=self.tokenizer.blank_token)
        return waveforms, transcripts
