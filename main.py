import urllib.request
import os
import tiktoken
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn


torch.manual_seed(123)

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


class EmbeddingLayer(nn.Module):
    def __init__(self, max_length, vocab_size=50257, output_dim=256):
        super().__init__()
        ## Embedding Layer ##
        self.token_embedding_layer = nn.Embedding(vocab_size, output_dim)
        self.pos_embedding_layer = nn.Embedding(max_length, output_dim)   # max_length represents context length
        self.pos_tokens = torch.arange(max_length)

    def forward(self, x):
        token_embeddings = self.token_embedding_layer(x)
        pos_embeddings = self.pos_embedding_layer(self.pos_tokens)
        input_embeddings = token_embeddings + pos_embeddings

        return input_embeddings

class GPTDatasetV1(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(text)

        for i in range(0, len(token_ids)-max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i+max_length]))
            self.target_ids.append(torch.tensor(token_ids[i+1:i+1+max_length]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader(text, max_length=256, stride=128, batch_size=4, 
                      drop_last=True, shuffle=True, num_workers=0) -> DataLoader:

    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(
        text=text,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last
    )

    return dataloader

if __name__ == "__main__":

    file = "the-verdict.txt"
    max_length = 4
    output_dim = 256

    if not os.path.isfile(file):
        url = ("https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt")
        file_path = "the-verdict.txt"
        urllib.request.urlretrieve(url, file_path)

    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    dataloader = create_dataloader(
        text=raw_text,
        max_length=max_length,
        stride=4,
        batch_size=8,
        drop_last=True,
        shuffle=False,
        num_workers=0
    )

    emb_layer = EmbeddingLayer(
        max_length=max_length,
        vocab_size=50527,       # according to tiktoken documentation
        output_dim=output_dim
    )

    attn_layer = CausalAttention(
        context_length=max_length,
        input_dim=output_dim,
        output_dim=output_dim,
    )


    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    input_embeddings = emb_layer(inputs)
    context_vectors = attn_layer(input_embeddings)

    print("context_vectors: ", context_vectors.shape)

    
    

    
