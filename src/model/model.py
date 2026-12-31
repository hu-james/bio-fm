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
        # Q, K, V become (B, n_heads, T, d_head)
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        K = K.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        V = V.view(B, T, self.n_heads, self.d_head).transpose(1,2)

        # frequency schedule by dimension position
        b = 10000
        idx = torch.arange(0, self.d_head, 2, dtype=torch.float32) 
        theta = 1.0 / (b ** (idx / self.d_head)) 

        # frequencies given theta and position n with shape (T, d_head // 2)
        frequencies= torch.outer(torch.arange(T, dtype=torch.float32), theta)

        # sin/cos vectors are shape (T, d_head)
        cos = torch.repeat_interleave(torch.cos(frequencies), 2, dim=-1)
        sin = torch.repeat_interleave(torch.sin(frequencies), 2, dim=-1)

        # get interleaved hidden embeddings [-x1, x0, -x3, x2, ... x_(d-1)]
        hidden_odd_Q, hidden_odd_K = -Q[..., 1::2], -K[..., 1::2]
        hidden_even_Q, hidden_even_K = Q[..., 0::2], K[..., 0::2]
        interleaved_Q = torch.stack((hidden_odd_Q, hidden_even_Q), dim=-1).flatten(start_dim=-2)
        interleaved_K = torch.stack((hidden_odd_K, hidden_even_K), dim=-1).flatten(start_dim=-2)

        # Q, K tensors rotated with RoPE 
        Q_rotated = Q * cos + interleaved_Q * sin
        K_rotated = K * cos + interleaved_K * sin





 

        
        
        
        attn_scores = (Q_rotated @ K_rotated.mT) / math.sqrt(self.d_head)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_weights = F.softmax(attn_scores.masked_fill(causal_mask, -torch.inf), dim=-1)
        # attn shape: (B n_head, T, D_head)
        attn = attn_weights @ V
        #final attention: (B, T, D)
        attn_merged = attn.transpose(1,2).contiguous().view(B, T, D)
        # return (B, T, D)
        return self.W_o(attn_merged)


        
         

        





 
       



    