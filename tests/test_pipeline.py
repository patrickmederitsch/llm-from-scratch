from src.dataset import create_dataloader
from src.model import GPTModel
from src.generation import token_ids_to_text

import json
import os
import urllib.request

import torch
import torch.nn.functional as F
import tiktoken

torch.manual_seed(123)


if __name__ == "__main__":

    with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)

    file = "data/the-verdict.txt"
    train_ratio = 0.9
    batch_size = 2

    if not os.path.isfile(file):
        url = ("https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt")
        file_path = "./data/the-verdict.txt"
        urllib.request.urlretrieve(url, file_path)

    with open(file, "r", encoding="utf-8") as f:
        raw_text = f.read()

    tokenizer = tiktoken.get_encoding("gpt2")

    dataloader = create_dataloader(
        text=raw_text,
        tokenizer=tokenizer,
        max_length=256,
        stride=256,
        batch_size=batch_size,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    model = GPTModel(config)
    with torch.no_grad():
        logits = model(inputs)
    
    probas = torch.softmax(logits, dim=-1)
    token_ids = torch.argmax(probas, dim=-1, keepdim=False)

    print("logits: ", logits.shape)
    print("probas: ", probas.shape)
    print("token_ids: ", token_ids.shape)

    print("inputs: ", token_ids_to_text(inputs[0], tokenizer))
    print("targets: ", token_ids_to_text(targets[0], tokenizer))
    print("outputs: ", token_ids_to_text(token_ids[0].flatten(), tokenizer))

    logits_flatten = logits.flatten(0,1)
    targets_flatten= targets.flatten()

    loss = F.cross_entropy(logits_flatten, targets_flatten)
    perplexity = torch.exp(loss)

    print("loss: ", loss)
    print("perplexity: ", perplexity)
    

