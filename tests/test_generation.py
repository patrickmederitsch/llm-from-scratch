from src.model import GPTModel
from src.generation import generate_text_simple
import json
import torch
import tiktoken

torch.manual_seed(123)

if __name__ == "__main__":

    with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)


    tokenizer = tiktoken.get_encoding("gpt2")
    text = "Hello, I am"

    model = GPTModel(config)
    model.eval()
    new_text = generate_text_simple(
        model,
        tokenizer,
        text,
        config["context_length"],
        6
    )
    print("text: ", new_text)


