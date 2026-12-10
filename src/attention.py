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

class MultiHeadAttention(nn.Module):
    """
    Conceptually thinking of the attention mechanism as dynamic information routing.
    Even though the weights are fixed at inference time, the representations of the tokens
    change based on the context. The different weight matrices in the attention mechanism and the different heads
    enable the model to conceptually focus on different aspects of how to process information and how to represent information.
    This gives the model a lot of flexibility. For what tasks the different weight matrices are exactly optimized is a different question.
    Still it is impressive, that giving the model so much flexibility, it is able to organize itself in a way to utilize it and learn its task. 
    """
    def __init__(self, context_length, num_heads, input_dim, output_dim, qkv_bias=False, dropout_rate=0.5):
        super().__init__()
        assert (output_dim % num_heads == 0), "output_dim must be a multiple of num_heads"

        self.output_dim = output_dim
        self.head_dim = output_dim // num_heads
        self.num_heads = num_heads

        self.W_query = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.W_key = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.W_value = nn.Linear(input_dim, output_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(output_dim, output_dim)
        self.dropout = nn.Dropout(dropout_rate)

        self.register_buffer(       # the mask is conceptually part of the Module but not an optimizable parameter, registering it 
            'mask',                 # as a buffer allows us to move the module between devices without managing the mask separately 
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )
    
    def forward(self, x):
        b, num_tokens, input_dim = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        ## Here we reshape the tensors to separate the each attention head
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        ## Transpose is needed for batched operations to work
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)     # [batch, num_head, num_tokens, head_dim]
        values = values.transpose(1, 2)

    
        attn_scores = queries @ keys.transpose(-2,-1) # [batch, num_head, num_tokens, head_dim] @ [batch, num_head, head_dim, num_tokens] -> [batch, num_head, num_tokens, num_tokens]
        attn_scores.masked_fill_(self.mask[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(
            attn_scores/(keys.shape[-1]**0.5), 
            dim=-1
        )

        context_vec = (self.dropout(attn_weights) @ values).transpose(1, 2)     # batched matrix multiplication
        context_vec = context_vec.reshape(b, num_tokens, self.output_dim)
        context_vec = self.out_proj(context_vec)    # we use an output projection to integrate the representations of the different attention heads

        return context_vec