import torch
import torch.nn as nn

from tokenizer import Tokenizer

def run_ctc_loss(log_probs, target, blank_token):
    loss_func = nn.CTCLoss(blank=blank_token, zero_infinity=True)

    input_lengths = tuple(log_probs.shape[1] for _ in range(log_probs.shape[0]))
    target_lengths = (target != blank_token).sum(dim=1)
    target_lengths = tuple(t.item() for t in target_lengths)

    input_seq_first = log_probs.permute(1,0,2)
    loss = loss_func(input_seq_first, target, input_lengths, target_lengths)
    return loss

def decode_ctc_loss(log_probs_batch, tokenizer: Tokenizer):
    pred_ids = log_probs_batch.argmax(dim=-1)
    decoded_texts = []

    for seq in pred_ids:
        prev = tokenizer.blank_token
        ids = []

        # remove duplicates and blank tokens
        for t in seq:
            if t != prev and t != tokenizer.blank_token:
                ids.append(t)
            prev = t

        # if words identified, add them to the text decoded. Otherwise, word is blank
        decoded_texts.append(tokenizer.decode(ids) if ids else "")
    return decoded_texts

def calc_total_loss(log_probs, target, blank_token, vq_loss, step, warmup_steps=1000):
    vq_loss_weight = max(0.5, 10.0 - (9.5) * step / warmup_steps)
    return run_ctc_loss(log_probs, target, blank_token) + vq_loss_weight * vq_loss
