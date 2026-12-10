from src.dataset import create_dataloader, GPTDatasetV1
from src.embedding import EmbeddingLayer
from src.attention import CausalAttention

import os
import urllib.request


if __name__ == "__main__":

    file = "./data/the-verdict.txt"
    max_length = 4
    output_dim = 256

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
