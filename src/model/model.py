import torch
import torch.nn as nn 
import torch.nn.functional as F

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
