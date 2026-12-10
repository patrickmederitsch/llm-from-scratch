import torch.nn as nn
import torch

class CausalAttention(nn.Module):
    def __init__(self, context_length, input_dim, output_dim, qkv_bias=False, dropout_rate=0.5):
        super().__init__()
        ## Attention Mechanism ##
        self.W_query = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.W_key = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.W_value = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer(
            'mask', 
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, input_dim = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
    
        attn_scores = queries @ keys.transpose(-2,-1)
        attn_scores.masked_fill_(self.mask[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(
            attn_scores/(keys.shape[-1]**0.5), 
            dim=-1
        )

        context_vectors = self.dropout(attn_weights) @ values     # batched matrix multiplication

        return context_vectors