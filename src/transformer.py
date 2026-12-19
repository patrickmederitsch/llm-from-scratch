import torch.nn as nn
from src.layers import LayerNorm, FeedForward
from src.attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm_1 = LayerNorm(cfg["emb_dim"])
        self.norm_2 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate_shortcut"])
        self.feed_forward = FeedForward(cfg)
        self.attn_layer = MultiHeadAttention(
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            input_dim=cfg["emb_dim"],
            output_dim=cfg["emb_dim"],
            qkv_bias=cfg["qkv_bias"],
            dropout_rate=cfg["drop_rate_attn"]
        )
        
    def forward(self, x):
        shortcut = x
        x = self.norm_1(x)
        x = self.attn_layer(x)
        x = self.drop(x)
        x = x + shortcut

        shortcut = x
        x = self.norm_2(x)
        x = self.feed_forward(x)
        x = self.drop(x)
        x = x + shortcut

        return x