from src.dataset import create_dataloader
from src.model import GPTModel
from src.train import train_model_simple

import json
import os
import urllib.request

import torch
import tiktoken


if __name__ == "__main__":
    torch.manual_seed(123)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)
    
    file = "data/the-verdict.txt"

    train_ratio = 0.9
    batch_size = 2
    num_epochs = 10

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

    checkpoint = torch.load("tests/logs/model_and_optimizer.pth", map_location="cpu")

    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004, weight_decay=0.1
    )
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    model.train()

    del checkpoint

    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer
    )

    
    