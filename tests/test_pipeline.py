from src.dataset import create_dataloader
from src.model import GPTModel
from src.generation import generate_text_simple

import json
import os
import urllib.request

import torch

torch.manual_seed(123)


if __name__ == "__main__":

    with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)

    file = "data/the-verdict.txt"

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

    model = GPTModel(config)
    logits = model(inputs)

    print("logits: ", logits.shape)
    

