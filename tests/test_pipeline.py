from src.dataset import create_dataloader, GPTDatasetV1
from src.embedding import EmbeddingLayer
from src.attention import MultiHeadAttention

import os
import urllib.request

import torch

torch.manual_seed(123)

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
        max_length=max_length,
        stride=max_length,
        batch_size=batch_size,
        drop_last=True,
        shuffle=False,
        num_workers=0
    )

    emb_layer = EmbeddingLayer(
        max_length=max_length,
        vocab_size=50527,       # according to tiktoken documentation
        output_dim=output_dim
    )

    attn_layer = MultiHeadAttention(
        context_length=max_length,
        num_heads=num_heads,
        input_dim=output_dim,
        output_dim=output_dim,
    )

    #print(dataloader.dataset)
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    input_embeddings = emb_layer(inputs)
    context_vectors = attn_layer(input_embeddings)

    print("context_vectors: ", context_vectors.shape)
