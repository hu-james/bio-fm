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


                            
    
     

                    

