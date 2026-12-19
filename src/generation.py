import torch

def generate_text_simple(model, idx, context_size, max_new_tokens):
    for _ in range(max_new_tokens):
        context_idx = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(context_idx)
        last_logit = logits[:, -1, :]
        probas = torch.softmax(last_logit, dim=-1)
        next_idx = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, next_idx), dim=-1)

    return idx