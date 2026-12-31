import torch
import numpy as np


@torch.no_grad()
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left {left.shape}, Right: {right.shape}"
        )

    left.copy_(torch.as_tensor(
        right,
        dtype=left.dtype,
        device=left.device
    ))

    return left

def load_weights_into_gpt(gpt, params):

    ## Embedding weights ##
    gpt.emb_layer.pos_embedding_layer.weight = assign(
        gpt.emb_layer.pos_embedding_layer.weight, 
        params['wpe']
    )
    gpt.emb_layer.token_embedding_layer.weight = assign(
        gpt.emb_layer.token_embedding_layer.weight, 
        params['wte']
    )

    for b in range(len(params["blocks"])):

        ## Attention weights ##
        q_w, k_w, v_w = np.split((params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].attn_layer.W_query.weight = assign(
            gpt.trf_blocks[b].attn_layer.W_query.weight, 
            q_w.T
        )
        gpt.trf_blocks[b].attn_layer.W_key.weight = assign(
            gpt.trf_blocks[b].attn_layer.W_key.weight, 
            k_w.T
        )
        gpt.trf_blocks[b].attn_layer.W_value.weight = assign(
            gpt.trf_blocks[b].attn_layer.W_value.weight, 
            v_w.T
        )

        ## Attention biases ##
        q_b, k_b, v_b = np.split((params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].attn_layer.W_query.bias = assign(
            gpt.trf_blocks[b].attn_layer.W_query.bias, 
            q_b
        )
        gpt.trf_blocks[b].attn_layer.W_key.bias = assign(
            gpt.trf_blocks[b].attn_layer.W_key.bias, 
            k_b
        )
        gpt.trf_blocks[b].attn_layer.W_value.bias = assign(
            gpt.trf_blocks[b].attn_layer.W_value.bias, 
            v_b
        )

        ## Attention projection weights & biases
        gpt.trf_blocks[b].attn_layer.out_proj.weight = assign(
            gpt.trf_blocks[b].attn_layer.out_proj.weight, 
            params["blocks"][b]["attn"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].attn_layer.out_proj.bias = assign(
            gpt.trf_blocks[b].attn_layer.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"]
        )

        ## Feed-Forward weights & biases ##
        gpt.trf_blocks[b].feed_forward.layers[0].weight = assign(
            gpt.trf_blocks[b].feed_forward.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T
        )
        gpt.trf_blocks[b].feed_forward.layers[0].bias = assign(
            gpt.trf_blocks[b].feed_forward.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"]
        )
        gpt.trf_blocks[b].feed_forward.layers[2].weight = assign(
            gpt.trf_blocks[b].feed_forward.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].feed_forward.layers[2].bias = assign(
            gpt.trf_blocks[b].feed_forward.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"]
        )

        ## Normalization weights & biases ##
        gpt.trf_blocks[b].norm_1.scale = assign(
            gpt.trf_blocks[b].norm_1.scale,
            params["blocks"][b]["ln_1"]["g"]
        )
        gpt.trf_blocks[b].norm_1.shift = assign(
            gpt.trf_blocks[b].norm_1.shift,
            params["blocks"][b]["ln_1"]["b"]
        )
        gpt.trf_blocks[b].norm_2.scale = assign(
            gpt.trf_blocks[b].norm_2.scale,
            params["blocks"][b]["ln_2"]["g"]
        )
        gpt.trf_blocks[b].norm_2.shift = assign(
            gpt.trf_blocks[b].norm_2.shift,
            params["blocks"][b]["ln_2"]["b"]
        )

    ## Final normaliation and projection weights & biases ##
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_layer.weight = assign(gpt.out_layer.weight, params["wte"])

