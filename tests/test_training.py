from src.dataset import create_dataloader
from src.model import GPTModel
from src.utils import calc_loss_loader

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
    split_idx = int(train_ratio * len(raw_text))
    train_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]

    train_loader = create_dataloader(
        text=train_text,
        tokenizer=tokenizer,
        max_length=256,
        stride=256,
        batch_size=batch_size,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader(
        text=val_text,
        tokenizer=tokenizer,
        max_length=256,
        stride=256,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    model = GPTModel(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    with torch.no_grad():
        train_loss = calc_loss_loader(model=model, dataloader=train_loader, device=device)
        val_loss = calc_loss_loader(model=model, dataloader=val_loader, device=device)

    print("Training loss: ", train_loss)
    print("Validation loss: ", val_loss)