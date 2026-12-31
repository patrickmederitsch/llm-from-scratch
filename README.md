# LLM from Scratch

A modular implementation of a GPT-style language model in PyTorch, following Sebastian Raschka’s [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch) and its [accompanying code examples](https://github.com/rasbt/LLMs-from-scratch). This project develops an understanding of LLM internals, provides reusable model components, and establishes a foundation for future architecture, training, and curriculum-learning research. It also forms part of the author's public AI research portfolio.

The initial implementation is an educational reproduction and adaptation of the book’s approach. The repository organizes the components into reusable modules, JSON configurations, and executable demonstrations; it does not claim independent invention of GPT or the book’s algorithms. Attention, normalization, GELU, transformer blocks, training, and decoding are expressed in local source code using PyTorch tensor operations and layers. Autograd, optimizers, and device execution come from PyTorch; GPT-2 byte-pair tokenization comes from `tiktoken`. Pretrained parameters originate from OpenAI GPT-2. See [Acknowledgements](#acknowledgements) for incorporated third-party code and attribution.

## Current implementation status

“Implemented” describes available code; it does not imply exhaustive automated testing or large-scale training validation.

| Component | Status and scope |
| --- | --- |
| Tokenization | Implemented through external `tiktoken.get_encoding("gpt2")`; no tokenizer trained or implemented locally. |
| Dataset preparation | `GPTDatasetV1` constructs sliding windows with next-token targets; configurable stride and PyTorch data loaders. Demonstrations split raw text into training and validation portions. |
| Embeddings | Learned token and absolute positional embeddings, summed before embedding dropout. |
| Attention | Local single-head causal attention and multi-head scaled dot-product attention, causal masks, attention-weight dropout, and multi-head output projection. |
| Transformer components | Local layer normalization, tanh-approximation GELU, 4× expansion feed-forward network, pre-normalization blocks, residual connections, and residual-branch dropout. |
| GPT architecture | Configurable decoder-only model, final normalization, and vocabulary projection with untied input/output weights. |
| Generation | Greedy decoding, temperature sampling, top-k filtering, context cropping, and optional EOS stopping. Use the sampling/EOS interface with a single prompt; batched sampling has limitations described below. |
| Training and validation | Next-token cross-entropy, optimizer updates, periodic training/validation loss, and generated samples through `train_model_simple`. |
| Loss and perplexity | Batch/loader loss helpers; `exp(loss)` perplexity demonstration in `tests/test_loss_function.py`. No standalone evaluation CLI. |
| Checkpoints | Training demonstration saves model and optimizer state dictionaries. Converted GPT-2 models save a bare model state dictionary. |
| Continuing training | Partial: restores model and optimizer states, then starts another training loop. Epoch, step, token totals, and RNG state are not restored. |
| Pretrained GPT-2 | Downloader, TensorFlow checkpoint reader, NumPy-to-PyTorch parameter mapping, and conversion CLI for four variants. |
| GPU execution | CUDA selection in training/pretrained demonstrations; model and batches can move to CUDA. CPU is supported. No distributed or mixed-precision training workflow. |
| Research experiments | Planned: alternative architectures, training strategies, curricula, and smaller-model learning studies. No tracked experiments yet. |

## Model architecture

[`GPTModel`](src/model.py) maps token IDs of shape `(batch, sequence)` to unnormalized logits of shape `(batch, sequence, vocab_size)`. Sequence length must not exceed `context_length`. Each transformer block normalizes before attention and before its feed-forward network. Attention dropout acts on softmax attention weights; residual dropout acts after the attention output projection and after the second feed-forward linear layer.

```mermaid
flowchart TD
    ids[Token IDs] --> tok[Learned token embeddings]
    pos[Position indices] --> pe[Learned positional embeddings]
    tok --> sum[Add embeddings]
    pe --> sum
    sum --> ed[Embedding dropout]
    ed --> x
    subgraph block[Transformer block - repeated n_layers times]
        x[Block input] --> ln1[Layer normalization 1]
        ln1 --> qkv[Linear Q, K, V - split into heads]
        qkv --> scores[Scaled dot products and causal mask]
        scores --> sm[Softmax]
        sm --> ad[Attention-weight dropout]
        ad --> av[Multiply by V and concatenate heads]
        av --> proj[Attention output projection]
        proj --> rd1[Residual dropout]
        rd1 --> add1[Add first residual]
        x --> add1
        add1 --> ln2[Layer normalization 2]
        ln2 --> fc1[Linear: emb_dim to 4 x emb_dim]
        fc1 --> gelu[GELU]
        gelu --> fc2[Linear: 4 x emb_dim to emb_dim]
        fc2 --> rd2[Residual dropout]
        rd2 --> add2[Add second residual]
        add1 --> add2
    end
    add2 --> fn[Final layer normalization]
    fn --> head[Bias-free vocabulary projection]
    head --> logits[Logits]
```

## Available model configurations

All configurations use vocabulary size **50,257**, context length **1,024**, `qkv_bias: true`, and dropout rates of **0.1** for `drop_rate_emb`, `drop_rate_attn`, and `drop_rate_shortcut`.

| Configuration | GPT-2 variant / nominal size | Actual parameters here | `emb_dim` | `n_heads` | `n_layers` | `context_length` | `vocab_size` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`gpt_small`](configs/gpt_small.json) | Small / 124M | 163,037,184 | 768 | 12 | 12 | 1,024 | 50,257 |
| [`gpt_medium`](configs/gpt_medium.json) | Medium / 355M | 406,286,336 | 1,024 | 16 | 24 | 1,024 | 50,257 |
| [`gpt_large`](configs/gpt_large.json) | Large / 774M | 838,359,040 | 1,280 | 20 | 36 | 1,024 | 50,257 |
| [`gpt_xl`](configs/gpt_xl.json) | XL / 1558M | 1,638,022,400 | 1,600 | 25 | 48 | 1,024 | 50,257 |

Actual counts are `sum(p.numel() for p in model.parameters())`, excluding buffers such as causal masks. Input token embeddings and the output projection are **not tied**. The pretrained loader copies the same GPT-2 embedding values into both, but they remain separate parameters. Nominal labels are checkpoint identifiers, not exact counts for this implementation.

## Repository structure

```text
.
├── configs/                     # Four GPT-2 architecture configurations
├── scripts/
│   └── prepare_gpt2.py           # Download, convert, and save pretrained weights
├── src/                         # Reusable model and training code
│   ├── attention.py             # Single-head and multi-head causal attention
│   ├── dataset.py               # Sliding-window dataset and data-loader factory
│   ├── embedding.py             # Token and positional embeddings
│   ├── generation.py            # Token conversion and autoregressive decoding
│   ├── layers.py                # LayerNorm, GELU, and feed-forward network
│   ├── model.py                 # GPTModel composition and forward pass
│   ├── transformer.py           # Pre-normalization transformer block
│   ├── train.py                 # Training loop with periodic evaluation
│   ├── utils.py                 # Model summaries and loss/evaluation helpers
│   └── pretrained/gpt2/
│       ├── download.py          # Third-party-derived downloader and TF reader
│       └── load_weights.py      # Map GPT-2 parameters into local modules
├── tests/                       # Executable demonstrations and manual checks
├── README.md
├── requirements.txt             # Core model, training, and generation dependencies
└── requirements-pretrained.txt  # Core plus optional GPT-2 conversion dependencies
```

`src/` supplies importable components; `scripts/` supplies a command-line entry point. The files under `tests/` are demonstrations, mostly behind `if __name__ == "__main__"`, rather than assertion-based pytest tests. `test_utils.py` runs on import.

Local `experiments/` and `notebooks/` directories are currently empty and contain no tracked files, so they will not appear in a clean clone. They are intended for research workflows and exploratory notebooks, respectively. Generated data, weights, checkpoints, environments, and caches are omitted from the tree.

## Installation

Use **Python 3.11**, the development target. The current development setup uses Miniforge on Ubuntu with an NVIDIA GPU; a GPU is not required. Other Python versions and operating systems have not been validated for this project.

### 1. Clone the repository

```bash
git clone https://github.com/patrickmederitsch/llm-from-scratch.git
cd llm-from-scratch
```

Run all subsequent commands from this repository root. There is no package build configuration or editable-install step.

### 2. Create an environment

With Miniforge/Conda:

```bash
conda create --name llm_scratch python=3.11 pip
conda activate llm_scratch
```

Alternatively, with Python 3.11 already installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate a venv with `.venv\Scripts\Activate.ps1`.

### 3. Install PyTorch and project dependencies

Upgrade pip inside the activated environment:

```bash
python -m pip install --upgrade pip
```

For **Linux/Windows CPU-only** execution:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For **NVIDIA CUDA**, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the command matching your operating system and supported CUDA build. Run its pip command with the activated environment's Python (`python -m pip`). Use the selector for other platforms as well; no single CUDA command applies to every driver/platform combination. This project only imports `torch`, so `torchvision` and `torchaudio` are unnecessary.

Install the core requirements after choosing the appropriate PyTorch build:

```bash
python -m pip install -r requirements.txt
```

This file declares `torch` and `tiktoken`; an already-installed compatible PyTorch build satisfies its `torch` entry. TensorFlow is unnecessary for training from scratch or loading an already-converted `.pth` state dictionary.

To download and convert the original GPT-2 TensorFlow checkpoints, also install:

```bash
python -m pip install -r requirements-pretrained.txt
```

The optional file includes the core requirements plus `numpy`, `requests`, `tensorflow`, and `tqdm`. TensorFlow is used to read checkpoints, not to train or run the local GPT model; TensorFlow GPU support is unnecessary. Requirements are intentionally unpinned direct dependencies, not an exact environment lock. Documentation smoke tests passed with Python 3.11.18, PyTorch 2.15.0+cu132, and tiktoken 0.14.0; this is a tested combination, not a minimum-version requirement.

### 4. Verify the environment

```bash
python -m pip check
python - <<'PY'
import sys
import torch
import tiktoken
from src.model import GPTModel
from src.dataset import create_dataloader
from src.train import train_model_simple

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Core imports OK")
PY
```

A false CUDA result is expected with a CPU build. If you intended to use CUDA, check the installed PyTorch build and NVIDIA driver before training. The first call to `tiktoken.get_encoding("gpt2")` may download and cache tokenizer assets; subsequent runs can use the cache.

## Quick start

Instantiate the existing small configuration and inspect a forward pass:

```bash
python - <<'PY'
import json
import torch
import tiktoken
from src.model import GPTModel
from src.generation import text_to_token_ids

with open("configs/gpt_small.json", encoding="utf-8") as f:
    config = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = tiktoken.get_encoding("gpt2")
model = GPTModel(config).to(device)
model.eval()
input_ids = text_to_token_ids("Hello, I am", tokenizer).to(device)
with torch.no_grad():
    logits = model(input_ids)

print("Device:", device)
print("Input shape:", tuple(input_ids.shape))
print("Output shape:", tuple(logits.shape))
PY
```

Expected input shape: `(1, 4)`; output shape: `(1, 4, 50257)`. This model is **randomly initialized** and will not produce meaningful text. Even the small configuration allocates about 0.61 GiB for float32 parameters alone; activations, masks, and device/runtime overhead require additional memory.

## Usage

### Prepare pretrained GPT-2 weights

Install the optional requirements first, then run:

```bash
python -m scripts.prepare_gpt2 --help
python -m scripts.prepare_gpt2 --model gpt_small
```

`--model` accepts `gpt_small` (default), `gpt_medium`, `gpt_large`, or `gpt_xl`. This is the only argument besides `--help`; there are no CLI flags for download source, output directory, training, or generation.

### Load a converted model and generate text

After preparing `gpt_small`:

```bash
python - <<'PY'
import json
import torch
import tiktoken
from src.model import GPTModel
from src.generation import generate_text

with open("configs/gpt_small.json", encoding="utf-8") as f:
    config = json.load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GPTModel(config)
state = torch.load("models/gpt2/124M/model.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
del state
model.to(device).eval()
tokenizer = tiktoken.get_encoding("gpt2")
print(generate_text(
    model=model,
    tokenizer=tokenizer,
    text="Every effort moves you",
    context_size=config["context_length"],
    max_new_tokens=25,
    temperature=0.8,
    top_k=50,
    eos_id=tokenizer.eot_token,
))
PY
```

Use `temperature=0.0` and `top_k=None` for greedy decoding. `generate_text_simple` also provides greedy decoding. Set `model.eval()` for inference: the decoding helpers disable gradient recording but do not switch off dropout themselves. Pass a nonempty prompt, `context_size <= config["context_length"]`, a positive sampling temperature, and a valid `top_k` when sampling; EOS stopping is intended for a single prompt.

### Train from scratch and continue from a checkpoint

The existing demonstrations train GPT-2 small for **10 epochs** with batch size 2, sequence length/stride 256, AdamW, and a 90/10 character-based training/validation split. They have hard-coded settings and no argument parser. These are training jobs, not lightweight installation checks.

Create directories expected by the scripts before running them. If `data/the-verdict.txt` is absent, they download the example text from Raschka’s reference repository.

```bash
mkdir -p data tests/logs
PYTHONPATH=. python tests/test_training.py
```

The script saves `tests/logs/model_and_optimizer.pth` with `model_state_dict` and `optimizer_state_dict`. To restore these states and run a further 10 epochs:

```bash
PYTHONPATH=. python tests/test_training_from_checkpoint.py
```

The continuation script requires the checkpoint and matching configuration. It resets training counters, does not restore RNG/data-loader position, and does not save an updated checkpoint at the end. It is not an exact interrupted-run resume.

### Evaluate a converted model

There is no dedicated evaluation CLI. This example evaluates next-token cross-entropy and `exp(loss)` on user-provided UTF-8 text at `data/evaluation.txt`, using the converted small model:

```bash
python - <<'PY'
import json
import math
from pathlib import Path
import torch
import tiktoken
from src.model import GPTModel
from src.dataset import create_dataloader
from src.utils import calc_loss_loader

config = json.loads(Path("configs/gpt_small.json").read_text(encoding="utf-8"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GPTModel(config)
model.load_state_dict(torch.load(
    "models/gpt2/124M/model.pth", map_location="cpu", weights_only=True
))
model.to(device).eval()
tokenizer = tiktoken.get_encoding("gpt2")
text = Path("data/evaluation.txt").read_text(encoding="utf-8")
loader = create_dataloader(
    text, tokenizer, max_length=128, stride=128,
    batch_size=1, drop_last=False, shuffle=False,
)
if len(loader) == 0:
    raise ValueError("Evaluation text needs at least 129 GPT-2 tokens")
with torch.no_grad():
    loss = calc_loss_loader(model, loader, device=device)
print(f"Loss: {loss:.4f}; perplexity: {math.exp(loss):.4f}")
PY
```

For a locally trained checkpoint, load the dictionary and pass `checkpoint["model_state_dict"]` to `model.load_state_dict` instead. For research evaluation, use held-out text; the training demonstrations only report their own split losses, not a standardized benchmark.

### Run the existing manual checks

From the repository root on Linux/macOS:

```bash
PYTHONPATH=. python tests/test_attention.py
PYTHONPATH=. python tests/test_utils.py
PYTHONPATH=. python tests/test_generation.py
mkdir -p data
PYTHONPATH=. python tests/test_loss_function.py
```

The generation check uses random weights. The loss check may download the example text and computes a loss/perplexity demonstration, not a held-out benchmark. These scripts print results without automated assertions. `PYTHONPATH=.` makes root-level `src` imports available while executing a file under `tests/`; in PowerShell, set `$env:PYTHONPATH = "."` before the corresponding `python tests/...` commands.

`tests/test_load_pretrained.py` is a heavier integration demonstration: it hard-codes `gpt_large` and can download/convert 774M weights. It is intentionally excluded from the lightweight commands above. There is no established pytest suite to run with `python -m pytest`.

## Pretrained weights and checkpoints

[`scripts/prepare_gpt2.py`](scripts/prepare_gpt2.py) maps each configuration to a GPT-2 checkpoint identifier:

| Configuration | Download directory | Converted model |
| --- | --- | --- |
| `gpt_small` | `models/gpt2/124M/` | `models/gpt2/124M/model.pth` |
| `gpt_medium` | `models/gpt2/355M/` | `models/gpt2/355M/model.pth` |
| `gpt_large` | `models/gpt2/774M/` | `models/gpt2/774M/model.pth` |
| `gpt_xl` | `models/gpt2/1558M/` | `models/gpt2/1558M/model.pth` |

The [downloader](src/pretrained/gpt2/download.py) tries OpenAI’s public host, then Raschka’s Hugging Face mirror, then his Backblaze mirror. It downloads checkpoint metadata, TensorFlow parameter files, `hparams.json`, `encoder.json`, and `vocab.bpe`. Existing files are checked against the server's reported content length when available; this is not checksum verification. The Python `download_and_load_gpt2(model_size, models_dir, source=None)` API can restrict the host with `source="openai"`, `"hf"`, or `"backblaze"`; the CLI does not expose this setting.

TensorFlow reads checkpoint variables into nested NumPy arrays. [`load_weights_into_gpt`](src/pretrained/gpt2/load_weights.py) splits the combined query/key/value parameters, transposes the relevant projection matrices, and copies embeddings, attention, feed-forward, and normalization parameters into the local PyTorch model. The preparation script saves a bare `state_dict`, with no optimizer state or training metadata. Loading that converted state dictionary requires only the core dependencies.

Conversion runs on CPU and retains TensorFlow/NumPy parameters alongside the PyTorch model; allow RAM and disk space for both the original and converted weights. Float32 model parameters alone range from about 0.61 GiB (small) to 6.10 GiB (XL). Training additionally needs gradients, optimizer states, activations, and runtime overhead; inference does not require the optimizer. Available memory and sequence length determine practical limits.

[`.gitignore`](.gitignore) excludes downloaded size directories (`124M/`, `355M/`, `774M/`, `1558M/`), `.pt`/`.pth`/`.safetensors` files, `checkpoints/`, `data/`, `datasets/`, logs, virtual environments, and Python/notebook caches.

## Known limitations

- `train_model_simple` assigns `tokens_seen = input_batch.numel()` each step rather than accumulating it, so its returned token history is not a cumulative training-progress measure.
- `generate_tokens` uses a top-k threshold expression that does not correctly broadcast for general multi-example batches, and its EOS condition tests a tensor as a Python boolean. Use the documented single-prompt API; general batched sampling/EOS handling needs correction.
- Checkpoints omit configuration, epoch/step, and RNG state. Continuation does not save new weights. Exact resumption and automatic checkpoint management remain future improvements.
- `evaluate_model` and `generate_and_print_sample` return the model to training mode unconditionally. For standalone inference/evaluation, set `eval()` explicitly and use a `torch.no_grad()` context as above.
- Demonstrations expect output/data directories to exist, use hard-coded settings, and do not provide automated correctness coverage.

## Future research directions

Planned interests include alternative model architectures, different training strategies, curriculum learning, and the learning capabilities of smaller language models. These are intended research directions, not claims of experiments already conducted in this repository.

## Acknowledgements

Sebastian Raschka’s [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch) and [reference implementation](https://github.com/rasbt/LLMs-from-scratch) provide the primary educational foundation and code examples for this project. The initial GPT implementation follows that material; repository organization and adaptations should be understood in that context. Future independent research is a separate goal.

[`src/pretrained/gpt2/download.py`](src/pretrained/gpt2/download.py) directly incorporates/adapts Raschka’s downloader and TensorFlow checkpoint reader and retains its copyright header:

> Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).

The parameter mapping and other book-style components also follow the reference approach; the repository does not establish independent provenance for each function. Review upstream attribution obligations before redistribution: the downloader references `LICENSE.txt`, but no such file or repository-level license is currently present. This README does not select a license or grant additional rights.

Additional dependencies and model sources:

- [PyTorch](https://pytorch.org/): tensors, neural-network primitives, autograd, optimizers, and device support.
- [OpenAI tiktoken](https://github.com/openai/tiktoken): external GPT-2 byte-pair tokenizer.
- [OpenAI GPT-2](https://github.com/openai/gpt-2): pretrained model parameters and architecture reference.
- [TensorFlow](https://www.tensorflow.org/): optional original-checkpoint reader; NumPy, Requests, and tqdm support conversion and downloading.
