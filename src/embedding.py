import torch.nn as nn
import torch

class EmbeddingLayer(nn.Module):
    def __init__(self, max_length, vocab_size=50257, output_dim=256):
        super().__init__()
        ## Embedding Layer ##
        self.token_embedding_layer = nn.Embedding(vocab_size, output_dim)
        self.pos_embedding_layer = nn.Embedding(max_length, output_dim)   # max_length represents context length

    def forward(self, x):
        batch_size, seq_len = x.shape
        token_embeddings = self.token_embedding_layer(x)
        pos_embeddings = self.pos_embedding_layer(torch.arange(seq_len, device=x.device))
        input_embeddings = token_embeddings + pos_embeddings

        return input_embeddings