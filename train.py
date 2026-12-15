import torch
import numpy as np
import ctc_loss
from difflib import SequenceMatcher

import data_processing
from model import Eargasm3
import tokenizer as tk

SAVE_PATH = "eargasm3"

tokenizer = tk.Tokenizer()
if torch.cuda.is_available():
    device = "cuda"
elif torch.mps.is_available():
    device = "mps"
else:
    device = "cpu"
device = torch.device(device)
print("device:", device)

model = Eargasm3().to(device)

print("loading dataset")
train_data, valid_data = data_processing.load_libre_speach()
processor = data_processing.DataProcessor(tokenizer)

def train_model(train_data, valid_data, lr=0.0005, batch_size=32, epochs=2000):
    optim = torch.optim.Adam(model.parameters(), lr) # momentum isnt real

    train_loader = torch.utils.data.DataLoader(train_data, shuffle=True, batch_size=batch_size,collate_fn=processor.collate)
    valid_loader = torch.utils.data.DataLoader(valid_data, shuffle=False, batch_size=batch_size,collate_fn=processor.collate)

    steps = 0
    print("training")
    for i in range(epochs):
        model.train()
        for k, (waveforms, transcripts) in enumerate(train_loader):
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
            steps += 1
            print(f"epoch={i+1}/{epochs} batch={k+1}/{len(train_loader)} ctc loss={ctc_loss_val.item()} vq loss={vq_loss.item()}")

        model.eval()
        valid_accs = []

        # We calculate validation accuracy by just comparing the string output of the model to the transcript
        # This is probably not the most robust way of doing things, but it's probably fine.
        model.eval()
        for k, (waveforms, transcripts) in enumerate(valid_loader):
            print(f"calculating validation accuracy={k+1}/{len(valid_loader)}")
            waveforms = waveforms.to(device)
            transcripts = transcripts.to(device)

            output, _ = model(waveforms)

            for j in range(len(transcripts)):
                target = tokenizer.decode(transcripts[j])
                out = tokenizer.decode(torch.argmax(output[j], dim=-1))
                valid_accs.append(SequenceMatcher(None, out, target).ratio())
                if i == 0 and j <= 5:
                    print(f"sample target={target}")
                    print(f"sample output={out}")
                    print()

        print(f"epoch={i+1}/{epochs} validation accuracy={np.mean(valid_accs)}")
        model.save(SAVE_PATH)



train_model(train_data, valid_data)
