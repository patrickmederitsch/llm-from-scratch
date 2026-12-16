from src.dataset import create_dataloader, GPTDatasetV1
from src.embedding import EmbeddingLayer
from src.attention import MultiHeadAttention

import os
import urllib.request

import torch
import torch.nn as nn


torch.manual_seed(123)

GPT_CONFIG_124M = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": False       # Query-Key-Value bias
}

class DummyGPTModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        self.emb_layer = EmbeddingLayer(
            max_length=cfg["context_length"], 
            vocab_size=cfg["vocab_size"],
            output_dim=cfg["emb_dim"]
        )
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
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

class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        pass

    def forward(self, x):
        return x

class LayerNorm(nn.Module):
    def __init__(self, layer_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(layer_dim))
        self.shift = nn.Parameter(torch.zeros(layer_dim))

    def forward(self, x):
        x_mean = x.mean(dim=-1, keepdim=True)
        x_var = x.var(dim=-1, keepdim=True, unbiased=False)     # Bessel's correction is not applied to ensure compatibility with GPT-2 model
        x_norm = (x-x_mean) / (torch.sqrt(x_var) + self.eps)
        return (self.scale * x_norm) + self.shift

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
            ))

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        return self.layers(x)

if __name__ == "__main__":

    file = "./data/the-verdict.txt"
    max_length = 1024
    output_dim = 768
    batch_size = 4
    num_heads = 12

    if not os.path.isfile(file):
        url = ("https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt")
        file_path = "./data/the-verdict.txt"
        urllib.request.urlretrieve(url, file_path)

    with open(file, "r", encoding="utf-8") as f:
        raw_text = f.read()


    dataloader = create_dataloader(
        text=raw_text,
        max_length=max_length//2,
        stride=max_length//2,
        batch_size=batch_size,
        drop_last=True,
        shuffle=False,
        num_workers=0
    )

    

    #attn_layer = MultiHeadAttention(
    #    context_length=max_length,
    #    num_heads=num_heads,
    #    input_dim=output_dim,
    #    output_dim=output_dim,
    #)

    #print(dataloader.dataset)
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    #model = DummyGPTModel(GPT_CONFIG_124M)
    #logits = model(inputs)


    #input_embeddings = emb_layer(inputs)
    #context_vectors = attn_layer(input_embeddings)

    #print("context_vectors: ", context_vectors.shape)
