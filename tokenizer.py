class ProteinTokenizer: 

    # special tokens: padding, beginning of seq, end of seq, unknown
    special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
    vocab = list("ACDEFGHIKLMNPQRSTVWY") + special_tokens

    stoi = {ch : idx for idx, ch in enumerate(vocab)}
    itos = {v : k for k, v in stoi.items()}

    def __init__(self): 
        pass

    def encode(self, seq: str, add_special_tokens: bool = True) -> list[int]:
        # remove white space and make everything uppercase
        seq_cleaned = "".join(seq.split()).upper()

        # integer encode chars in vocab, otherwise use unknown token 
        seq_encoded = [self.stoi.get(ch, self.stoi["<UNK>"]) for ch in seq_cleaned]
        if add_special_tokens: 
            seq_encoded.insert(0, self.stoi["<BOS>"])
            seq_encoded.append(self.stoi["<EOS>"])    
        return seq_encoded
    
    def decode(self, seq: list[int], skip_special_tokens: bool = True) -> str: 
        pass
