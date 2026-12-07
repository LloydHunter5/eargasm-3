import torch


CHAR_SET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ ") + ['']

class Tokenizer():
    def __init__(self, char_set=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ ")+['']) -> None:
        self.char_set = char_set
        self.char_to_token = {}

        for i,c in enumerate(char_set):
            self.char_to_token[c] = i

    def tokenize(self, text: str) -> torch.Tensor:
        text = text.upper()
        tokens = []
        for c in text:
            if c not in self.char_to_token:
                continue
            tokens.append(self.char_to_token[c])
        return torch.Tensor(tokens)
