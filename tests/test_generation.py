from src.model import GPTModel
from src.generation import generate_text_simple, generate_text
import json
import torch
import tiktoken

torch.manual_seed(123)

CPU = "cpu"
GPU = "cuda:0"


if __name__ == "__main__":
    device = CPU

    with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)


    tokenizer = tiktoken.get_encoding("gpt2")
    text = "Hello, I am"

    model = GPTModel(config)
    model.to(device)
    model.eval()

    new_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        text=text,
        context_size=config["context_length"],
        max_new_tokens=6,
        top_k=25,
        temperature=1.4
    )
    
    print("Output text:\n", new_text)


