import torch.nn as nn
from src.embedding import EmbeddingLayer
from src.layers import LayerNorm
from src.transformer import TransformerBlock


class GPTModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        self.emb_layer = EmbeddingLayer(
            max_length=cfg["context_length"], 
            vocab_size=cfg["vocab_size"],
            output_dim=cfg["emb_dim"]
        )
        self.drop_emb = nn.Dropout(cfg["drop_rate_emb"])
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_layer = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        x = self.emb_layer(in_idx)  # create embeddings (positional embedding already incorporated)
        x = self.drop_emb(x)        # apply dropout on the embeddings
        x = self.trf_blocks(x)      # apply transformer blocks
        x = self.final_norm(x)      # apply layer normalization
        logits = self.out_layer(x)  # apply final output layer to create logits

        return logits