from src.model import GPTModel
from src.pretrained.gpt2.download import download_and_load_gpt2
from src.pretrained.gpt2.load_weights import load_weights_into_gpt

import argparse
import json
import torch
from pathlib import Path


NAME_TO_SIZE = {
    "gpt_small": "124M",
    "gpt_medium": "355M",
    "gpt_large": "774M",
    "gpt_xl": "1558M"
}


def main():
    parser = argparse.ArgumentParser(
        description="Download and convert pretrained GPT-2 weights."
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=NAME_TO_SIZE.keys(),
        default="gpt_small",
        help="GPT-2 model variant (default: gpt_small)"
    )

    args = parser.parse_args()

    model_name = args.model
    model_size = NAME_TO_SIZE[model_name]

    config_path = Path("configs") / f"{model_name}.json"
    models_dir = Path("models/gpt2")

    with open(config_path, "r") as f:
        config = json.load(f)

    settings, params = download_and_load_gpt2(
        model_size=model_size,
        models_dir=models_dir
    )

    model = GPTModel(config)
    load_weights_into_gpt(model, params)

    output_dir = models_dir / model_size
    torch.save(model.state_dict(), output_dir / "model.pth")

    print(f"Successfully prepared {model_name} ({model_size})")
    print(f"Saved to: {output_dir / 'model.pth'}")


if __name__ == "__main__":
    main()