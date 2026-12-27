import torch
import torch.nn as nn 
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # X is shape (B, T, D), normalized X is also (B, T, D)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.gamma

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int): 
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        #shape of w_up, w_gate tensors: (hidden_dim, dim)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)

        #shape of w_down: (dim, hidden_dim)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        # (B, T, D)
        return self.w_down((F.silu(self.w_gate(x)) * (self.w_up(x))))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        assert dim % n_heads == 0
        self.d_head = dim // n_heads

        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)



    def forward(self, x):
        # Q, K, V are (B, T, D)
        # ex. Q has form [Wq1(x) , ... Wqh(x)] where each Wx is shape (B, T, d_head)
        B, T, D = x.shape
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)

        # D = n_heads * d_head 
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        K = K.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        V = V.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        # TODO: apply RoPE to Q, K       
        attn_scores = (Q @ K.mT) / math.sqrt(self.d_head)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_weights = F.softmax(attn_scores.masked_fill(causal_mask, -torch.inf), dim=-1)
        # attn shape: (B n_head, T, D_head)
        attn = attn_weights @ V
        #final attention: (B, T, D)
        attn_merged = attn.transpose(1,2).contiguous().view(B, T, D)
        # return (B, T, D)
        return self.W_o(attn_merged)


        
         

        





 
       



    