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
    
    text = tokenizer.decode(ids.squeeze(0).tolist())    # remove batch dimension and convert to list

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
    id_tensor = text_to_token_ids(
        text, 
        tokenizer
    )
    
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
