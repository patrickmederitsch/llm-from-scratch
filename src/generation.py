import torch

def text_to_token_ids(text: str, tokenizer):
    """
    Args:
        text: string
        tokenizer: tiktoken object

    Returns:
        tensor of shape (1, num_tokens)
    """

    id_list = tokenizer.encode(
        text, 
        allowed_special={'<|endoftext|>'}
    )
    id_tensor = torch.tensor(id_list).unsqueeze(0)  # adding batch dimension

    return id_tensor

def token_ids_to_text(ids: torch.Tensor, tokenizer) -> str:
    """
    Args:
        ids: tensor of shape (num_tokens).
        tokenizer: tiktoken object

    Returns:
        string
    """
    
    text = tokenizer.decode(ids.squeeze(0).tolist())    # remove batch dimension and convert to list, additionally the tolist() method moves everything to CPU memory

    return text

def generate_tokens_greedy(model, idx, context_size, max_new_tokens):
    for _ in range(max_new_tokens):
        context_idx = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(context_idx)
        last_logit = logits[:, -1, :]
        probas = torch.softmax(last_logit, dim=-1)
        next_idx = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, next_idx), dim=-1)

    return idx

def generate_text_simple(model, tokenizer, text, context_size, max_new_tokens):
    device = next(model.parameters()).device
    id_tensor = text_to_token_ids(
        text, 
        tokenizer
    ).to(device)
    
    ids_generated = generate_tokens_greedy(
        model, 
        id_tensor,
        context_size,
        max_new_tokens
    )
    
    text = token_ids_to_text(
        ids_generated,
        tokenizer
    )

    return text

def generate_and_print_sample(model, tokenizer, start_context):
    model.eval()
    context_size = model.emb_layer.pos_embedding_layer.weight.shape[0]
    with torch.no_grad():
        generated_text = generate_text_simple(
            model, tokenizer, start_context, context_size, max_new_tokens=50
        )
    print(generated_text.replace("\n", " "))
    model.train()

def softmax_with_temperature(logits, temperature, dim=-1):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=dim)

def generate_tokens(model, idx, context_size, max_new_tokens, temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        context_idx = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(context_idx)
        logits = logits[:, -1, :]   # shape [batch, context, vocab] -> [batch, vocab]
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            logits = torch.where(
                logits < top_logits[:, -1],    # last element is the smallest of the top k logits, top k logits are returned it descending order
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )
        if temperature > 0.0:
            probas = softmax_with_temperature(logits, temperature, dim=-1)
            next_idx = torch.multinomial(probas, num_samples=1)
        else:
            next_idx = torch.argmax(logits, dim=-1, keepdim=True)
        if next_idx == eos_id:
            break
        idx = torch.cat((idx, next_idx), dim=-1)

    return idx

def generate_text(model, tokenizer, text, context_size, max_new_tokens, 
                  temperature=0.0, top_k=None, eos_id=None):
    
    device = next(model.parameters()).device
    id_tensor = text_to_token_ids(
        text, 
        tokenizer
    ).to(device)
    
    ids_generated = generate_tokens(
        model, 
        id_tensor,
        context_size,
        max_new_tokens,
        temperature,
        top_k,
        eos_id
    )
    
    text = token_ids_to_text(
        ids_generated,
        tokenizer
    )

    return text