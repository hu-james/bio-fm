from src.data.data import tokenize_and_save, PackedProteinDataset
from src.data.tokenizer import ProteinTokenizer
from src.model.model import TransformerLM

import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

# tokenize and prepare torch toy dataset
tokenizer = ProteinTokenizer()
tokenize_and_save("data/raw/toy_protein.fasta", "data/processed/toy_protein.bin", tokenizer)
toy_dataset = PackedProteinDataset("data/processed/toy_protein.bin", context_len=64)

# init data loader
batch_size = 2
dataloader = DataLoader(toy_dataset, batch_size=batch_size, shuffle=False)
x, y = next(iter(dataloader))

plm = TransformerLM(dim=64, hidden_dim_ffn=192, n_heads=4, max_seq_len=64, n_layers=2, vocab_size=len(tokenizer.vocab))
optimizer = optim.AdamW(plm.parameters(), lr=3e-3)

for i in range(200): 
    optimizer.zero_grad(set_to_none=True)
    # output logits as (B, T, vocab_size)
    outputs = plm(x)

    # flatten output logits into (B * T, vocab_size)
    outputs = outputs.view(-1, plm.vocab_size)
    #flatten y to (B * T,)
    y = y.view(-1)

    # apply softmax to output logits and compute cross entropy loss
    loss = F.cross_entropy(outputs, y)
    # run backprop
    loss.backward()

    if i % 20 == 0: 
        print(f"Cross entropy loss for step {i}:", loss.item())
    
    # weight update
    optimizer.step()

