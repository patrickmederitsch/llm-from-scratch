from src.dataset import create_dataloader
from src.model import GPTModel
from src.generation import generate_text_simple

import json
import os
import urllib.request

import torch


import tiktoken

torch.manual_seed(123)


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

    tokenizer = tiktoken.get_encoding("gpt2")
    text = "Hello, I am"

    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)   # adding batch dimension
    print("encoded: ", encoded_tensor)
    model = GPTModel(config)
    model.eval()
    out = generate_text_simple(model, encoded_tensor, config["context_length"], 6)
    print("out: ", out)
    decoded = tokenizer.decode(out.squeeze(0).tolist())
    print("decoded: ", decoded)

