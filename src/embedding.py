import torch.nn as nn
import torch

class EmbeddingLayer(nn.Module):
    def __init__(self, max_length: int, vocab_size: int=50257, output_dim: int=256):
        super().__init__()
        ## Embedding Layer ##
        self.max_length = max_length
        self.token_embedding_layer = nn.Embedding(vocab_size, output_dim)
        self.pos_embedding_layer = nn.Embedding(max_length, output_dim)   # max_length represents context length

    def forward(self, x):
        """
        Args:
            x: Token IDs of shape (batch_size, seq_len).

        Returns:
            Embeddings of shape (batch_size, seq_len, output_dim).
        """
        seq_len = x.shape[1]

        if seq_len > self.max_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum context length {self.max_length}"
            )

        token_embeddings = self.token_embedding_layer(x)
        pos_embeddings = self.pos_embedding_layer(torch.arange(seq_len, device=x.device))
        input_embeddings = token_embeddings + pos_embeddings

        return input_embeddings