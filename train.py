import torch
import torch.nn as nn
import ctc_loss

import data_processing
from model import Eargasm3
import tokenizer as tk
from tqdm import tqdm

tokenizer = tk.Tokenizer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Eargasm3().to(device)

train_data, valid_data = data_processing.load_libre_speach()
processor = data_processing.DataProcessor(tokenizer)

def train_model(train_data, valid_data, lr=1e-3, momentum=0.9, batch_size=64, epochs=1000):
    optim = torch.optim.Adam(model.parameters(), lr)

    train_loader = torch.utils.data.DataLoader(train_data, shuffle=True, batch_size=batch_size,collate_fn=processor.collate)
    valid_loader = torch.utils.data.DataLoader(valid_data, shuffle=False, batch_size=batch_size,collate_fn=processor.collate)

    torch.autograd.set_detect_anomaly(True, check_nan=False)
    steps = 0
    for i in range(epochs):
        model.train()
        for waveforms, transcripts in train_loader:
            waveforms = waveforms.to(device)
            transcripts = transcripts.to(device)

            output, vq_loss = model(waveforms)
            
            ctc_loss_val = ctc_loss.run_ctc_loss(output, transcripts, tokenizer.blank_token)
            vq_weight = max(0.5, 10.0 - 9.5 * (steps / epochs))
            loss = ctc_loss_val + vq_weight * vq_loss
            if torch.isinf(loss) or torch.isnan(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optim.step()
            print("EPOCH:", i+1, "CTC LOSS:", ctc_loss_val.item(), "VQ_LOSS:", vq_loss.item())
            print("ACTUAL:", tokenizer.decode(transcripts[0]))
            print("OUTPUT:", tokenizer.decode(output[0].argmax(dim=-1)))
            steps += 1



train_model(train_data, valid_data)
