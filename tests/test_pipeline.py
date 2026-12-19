from src.dataset import create_dataloader, GPTDatasetV1
from src.embedding import EmbeddingLayer
from src.attention import MultiHeadAttention

import os
import urllib.request

import torch
import torch.nn as nn


import tiktoken

torch.manual_seed(123)

CONFIG_GPT_SMALL = {
    "name": "GPT-2 small",
    "vocab_size": 50257,        # Vocabulary size
    "context_length": 1024,     # Context length
    "emb_dim": 768,             # Embedding dimension
    "n_heads": 12,              # Number of attention heads
    "n_layers": 12,             # Number of layers
    "drop_rate_emb": 0.1,       # Dropout rate embedding layer
    "drop_rate_attn": 0.1,      # Dropout rate attention module
    "drop_rate_shortcut": 0.1,  # Dropout rate shortcut layer
    "qkv_bias": False           # Query-Key-Value bias
}

CONFIG_GPT_MEDIUM = {
    "name": "GPT-2 medium",
    "vocab_size": 50257,        # Vocabulary size
    "context_length": 1024,     # Context length
    "emb_dim": 1024,            # Embedding dimension
    "n_heads": 16,              # Number of attention heads
    "n_layers": 24,             # Number of layers
    "drop_rate_emb": 0.1,       # Dropout rate embedding layer
    "drop_rate_attn": 0.1,      # Dropout rate attention module
    "drop_rate_shortcut": 0.1,  # Dropout rate shortcut layer
    "qkv_bias": False           # Query-Key-Value bias
}

CONFIG_GPT_LARGE = {
    "name": "GPT-2 large",
    "vocab_size": 50257,        # Vocabulary size
    "context_length": 1024,     # Context length
    "emb_dim": 1280,            # Embedding dimension
    "n_heads": 20,              # Number of attention heads
    "n_layers": 36,             # Number of layers
    "drop_rate_emb": 0.1,       # Dropout rate embedding layer
    "drop_rate_attn": 0.1,      # Dropout rate attention module
    "drop_rate_shortcut": 0.1,  # Dropout rate shortcut layer
    "qkv_bias": False           # Query-Key-Value bias
}

CONFIG_GPT_XL = {
    "name": "GPT-2 XL",
    "vocab_size": 50257,        # Vocabulary size
    "context_length": 1024,     # Context length
    "emb_dim": 1600,            # Embedding dimension
    "n_heads": 25,              # Number of attention heads
    "n_layers": 48,             # Number of layers
    "drop_rate_emb": 0.1,       # Dropout rate embedding layer
    "drop_rate_attn": 0.1,      # Dropout rate attention module
    "drop_rate_shortcut": 0.1,  # Dropout rate shortcut layer
    "qkv_bias": False           # Query-Key-Value bias
}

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

def print_model_size(model_conf, inputs):
    print("Model name: ", model_conf["name"])
    
    model = GPTModel(model_conf)
    logits = model(inputs)

    print("logits: ", logits.shape)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params:,}")


    total_size_bytes = total_params * 4     # assuming float32, 4 bytes per parameter
    total_size_mb = total_size_bytes / (1024 * 1024)
    print(f"Total size of the model: {total_size_mb:.2f} MB")
    print()

def generate_text_simple(model, idx, context_size, max_new_tokens):
    for _ in range(max_new_tokens):
        context_idx = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(context_idx)
        last_logit = logits[:, -1, :]
        probas = torch.softmax(last_logit, dim=-1)
        next_idx = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, next_idx), dim=-1)

    return idx

if __name__ == "__main__":

    file = "./data/the-verdict.txt"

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
        max_length=10,
        stride=10,
        batch_size=2,
        drop_last=True,
        shuffle=False,
        num_workers=0
    )

    
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    #for model_conf in [CONFIG_GPT_SMALL, CONFIG_GPT_MEDIUM, CONFIG_GPT_LARGE, CONFIG_GPT_XL]:
    #    print_model_size(model_conf, inputs)

    tokenizer = tiktoken.get_encoding("gpt2")
    text = "Hello, I am"

    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)   # adding batch dimension
    print("encoded: ", encoded_tensor)
    model = GPTModel(CONFIG_GPT_SMALL)
    model.eval()
    out = generate_text_simple(model, encoded_tensor, CONFIG_GPT_SMALL["context_length"], 6)
    print("out: ", out)
    decoded = tokenizer.decode(out.squeeze(0).tolist())
    print("decoded: ", decoded)

