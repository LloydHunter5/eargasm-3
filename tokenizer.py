import torch


class Tokenizer():
    def __init__(self, char_set=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ ")) -> None:
        self.char_set = char_set + ['']
        self.char_to_token = {}
        self.blank_token = len(char_set)

        for i,c in enumerate(char_set):
            self.char_to_token[c] = i

    def tokenize(self, text: str) -> torch.Tensor:
        text = text.upper()
        tokens = []
        prev = ''
        for c in text:
            if c not in self.char_to_token:
                continue
            if c == prev:
                tokens.append(self.blank_token)
            tokens.append(self.char_to_token[c])
            prev = c
        return torch.Tensor(tokens)

    def decode(self, seq):
        text = ""
        prev = -1
        for token in seq:
            token = int(token)
            if token != prev:
                prev = token
                char = self.char_set[token]
                text += char
        return text
