import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from src.tokenizer import ProteinTokenizer


def parse_fasta(path: str): 
    chunks = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file: 
            line = line.strip()
            if not line: 
                continue
            if line.startswith(">"):
                if chunks: 
                    yield "".join(chunks)
                    chunks = []
            else: 
                chunks.append(line)
        if chunks: 
            yield "".join(chunks)

def tokenize_and_save(fasta_path: str, out_path: str, tokenizer: ProteinTokenizer):
    with open(out_path, mode="wb") as f:
        for protein_seq in parse_fasta(fasta_path):
            np.asarray(tokenizer.encode(protein_seq), dtype=np.uint8).tofile(f)
                            
class PackedProteinDataset(Dataset):
    def __init__(self, data_path: str, context_len: int):
        self.data = np.memmap(data_path, mode="r", 
                              dtype=np.uint8) 
        self.context_len = context_len 

    def __len__(self):
        return max(0, (len(self.data) - 1) // self.context_len)
    
    def __getitem__(self, idx):
        start = idx * self.context_len
        x = torch.from_numpy(self.data[start: start+self.context_len].astype(np.int64))
        y = torch.from_numpy(self.data[start +1 : start + self.context_len + 1].astype(np.int64))
        return x, y 



     

                    

