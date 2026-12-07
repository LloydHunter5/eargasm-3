import torch
import torch.nn as nn

import tokenizer as tk



def train_model(xs, ys, lr=1e-3, momentum=0.9):
    optim = torch.optim.Adam(model.parameters(), lr)
    

  
        




def main():
    tokenizer = tk.get_tokenizer()
    blank_token = tokenizer.token_to_id("_") or 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TranscriberModel().to(device)
