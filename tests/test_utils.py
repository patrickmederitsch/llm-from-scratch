from src.model import GPTModel
from src.utils import print_model_summary
import torch
import json


with open("configs/gpt_small.json", "r") as f:
        config = json.load(f)

model = GPTModel(config)

inputs = torch.randint(
    0,
    config["vocab_size"],
    (2, 10)
)

print_model_summary(model, inputs)
