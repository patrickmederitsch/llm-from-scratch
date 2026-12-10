from src.attention import MultiHeadAttention
import torch


if __name__ == "__main__":
    batch_size = 8
    num_tokens = 256
    out_dim = 768

    mha = MultiHeadAttention(
        context_length=1024,
        num_heads=12,
        input_dim=768,
        output_dim=768
    )

    rand_tensor = torch.rand((batch_size, num_tokens, out_dim))
    print(rand_tensor.shape)

    context_vec = mha(rand_tensor)
    print(context_vec.shape)