import torch
import torch.nn as nn 
import torch.nn.functional as F
import math

def precompute_rope(d_head: int, max_seq_len: int, base: float = 10000.0):
    assert d_head % 2 == 0 

    # frequency schedule by dimension position
    idx = torch.arange(0, d_head, 2, dtype=torch.float32) 
    theta = 1.0 / (base ** (idx / d_head)) 

    # frequencies given theta and position n with shape (max_seq_len, d_head // 2)
    frequencies= torch.outer(torch.arange(max_seq_len, dtype=torch.float32), theta)

    # sin/cos vectors are shape (max_seq_len, d_head)
    cos = torch.repeat_interleave(torch.cos(frequencies), 2, dim=-1)
    sin = torch.repeat_interleave(torch.sin(frequencies), 2, dim=-1)

    return cos, sin

def apply_rope(X, cos, sin):
    
    T = X.shape[-2]
    assert T <= cos.shape[0]

    # get interleaved hidden embeddings [-x1, x0, -x3, x2, ... x_(d-1)]
    hidden_odd = -X[..., 1::2]
    hidden_even = X[..., 0::2]
    interleaved = torch.stack((hidden_odd, hidden_even), dim=-1).flatten(start_dim=-2)

    # Q or K tensor rotated with RoPE 
    X_rotated = X * cos[:T] + interleaved * sin[:T]

    return X_rotated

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



    def forward(self, x, cos, sin):
        # Q, K, V are (B, T, D)
        # ex. Q has form [Wq1(x) , ... Wqh(x)] where each Wx is shape (B, T, d_head)
        B, T, D = x.shape
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)

        # D = n_heads * d_head 
        # Q, K, V become (B, n_heads, T, d_head)
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        K = K.view(B, T, self.n_heads, self.d_head).transpose(1,2)
        V = V.view(B, T, self.n_heads, self.d_head).transpose(1,2)

        # Apply RoPE to Q, K embeddings
        Q_rotated, K_rotated = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)
        attn = F.scaled_dot_product_attention(Q_rotated, K_rotated, V, is_causal=True)

        '''
        FROM SCRATCH ATTENTION LOGIC - replaced w/ faster F.scaled_dot_product_attention 

        attn_scores = (Q_rotated @ K_rotated.mT) / math.sqrt(self.d_head)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_weights = F.softmax(attn_scores.masked_fill(causal_mask, -torch.inf), dim=-1)
        # attn shape: (B n_head, T, D_head)
        attn = attn_weights @ V
        '''

        #final attention: (B, T, D)
        attn_merged = attn.transpose(1,2).contiguous().view(B, T, D)
        # return (B, T, D)
        return self.W_o(attn_merged)

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim_ffn: int, n_heads: int): 
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.hidden_dim_ffn = hidden_dim_ffn

        self.RMSNorm_1 = RMSNorm(self.dim)
        self.RMSNorm_2 = RMSNorm(self.dim)

        self.AttentionBlock = CausalSelfAttention(self.dim, self.n_heads)
        self.SwiGLU = SwiGLU(self.dim, self.hidden_dim_ffn)

    def forward(self, x, cos, sin):
        h = x + self.AttentionBlock(self.RMSNorm_1(x), cos, sin)
        out = h + self.SwiGLU(self.RMSNorm_2(h))
        return out

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, hidden_dim_ffn: int, n_heads: int,  
                 max_seq_len: int, n_layers: int, rope_base: float = 10000.0):

        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.hidden_dim_ffn = hidden_dim_ffn
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers
        self.rope_base = rope_base

        # precompute RoPE sin, cos values and register into buffer
        assert dim % n_heads == 0 
        cos, sin = precompute_rope(dim // n_heads, max_seq_len, rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.vocab_embeddings = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, hidden_dim_ffn, n_heads) for i in range(n_layers)])
        self.final_RMSNorm = RMSNorm(self.dim)
        self.unembedding = nn.Linear(dim, vocab_size, bias=False)

        #apply weight intializations
        self.apply(self._init_weights)
        #residual depth scaling for W_o of attention block and w_down of SwiGLU
        residual_std = 0.02 / math.sqrt(2 * self.n_layers)
        for block in self.blocks: 
            nn.init.normal_(block.AttentionBlock.W_o.weight,
                            mean = 0.0, std=residual_std)
            nn.init.normal_(block.SwiGLU.w_down.weight,
                            mean=0.0, std=residual_std)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
    def forward(self, x):
        # convert token ID sequences to d-dimensional embeddings
        # (B, T) -> (B, T, D)
        h = self.vocab_embeddings(x)

        # pass through sequential transformer blocks
        # (B, T, D) -> (B, T, D)
        for block in self.blocks:
            h = block(h, self.cos, self.sin)

        #final normalization
        # (B, T, D) -> (B, T, D)
        h = self.final_RMSNorm(h)

        # pass through linear block to get logits for vocab
        # h (B,T,D) -> unembedding (B, T, vocab_size)
        out = self.unembedding(h)

        return out 









        
         

        





 
       



    