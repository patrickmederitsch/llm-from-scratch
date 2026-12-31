import torch
import json
from src.model import GPTModel
from src.pretrained.gpt2.download import download_and_load_gpt2
from src.pretrained.gpt2.load_weights import load_weights_into_gpt
from src.generation import generate_text
import tiktoken


if __name__ == "__main__":
    torch.manual_seed(123)
    name_to_size = {
        "gpt_small": "124M",
        "gpt_medium": "355M",
        "gpt_large": "774M",
        "gpt_xl": "1558M"
    }

    models_dir = "models/gpt2"
    model_name = "gpt_large"
    model_size = name_to_size[model_name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("configs/"+model_name+".json", "r") as f:
        config = json.load(f)

    tokenizer = tiktoken.get_encoding("gpt2")

    model = GPTModel(config)
    model.eval()
    

    settings, params = download_and_load_gpt2(
        model_size=model_size, models_dir=models_dir
    )

    load_weights_into_gpt(model, params)
    model.to(device)

    out_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        text="Every effort moves you",
        context_size=config["context_length"],
        max_new_tokens=25,
        temperature=1.5,
        top_k=50
    )

    print(
        "Output Text:\n"
        f"{out_text}"
    )