import torch
import torch.nn as nn

def print_model_size(model: type[nn.Module]) -> None:
    print("Model class: ", model.__class__.__name__)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Parameter size: {total_size_bytes / 1024**2:.2f} MiB")

def print_model_summary(
    model: nn.Module,
    inputs: torch.Tensor,
    show_architecture: bool = False
) -> None:

    print(f"Model: {model.__class__.__name__}")

    if show_architecture:
        print(model)

    # Perform a forward pass
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            outputs = model(inputs)
    finally:
        model.train(was_training)

    # Input and output dimensions
    print(f"Input shape:  {tuple(inputs.shape)}")
    print(f"Output shape: {tuple(outputs.shape)}")

    # Parameter counts
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nParameters by submodule:")

    for name, module in model.named_children():

        num_params = sum(
            p.numel() for p in module.parameters()
        )

        percentage = 100 * num_params / total_params

        print(
            f"{name:<20} "
            f"{num_params:>12,} "
            f"({percentage:5.1f}%)"
        )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    non_trainable_params = total_params - trainable_params

    # Parameter memory consumption
    total_size_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    total_size_mib = total_size_bytes / (1024**2)

    print("-" * 50)
    print(f"Total parameters:         {total_params:,}")
    print(f"Trainable parameters:     {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print(f"Parameter size:           {total_size_mib:.2f} MiB")
    print("-" * 50)

def calc_loss_batch(model, input_batch, target_batch, device="cpu") -> torch.Tensor:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    loss = nn.functional.cross_entropy(
        logits.flatten(0,1), 
        target_batch.flatten()
    )

    return loss

def calc_loss_loader(model, dataloader, num_batches=None, device="cpu") -> torch.Tensor:

    if len(dataloader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(dataloader)
    else:
        num_batches = min(num_batches, len(dataloader))
    
    total_loss = 0.
    for i, (input_batch, target_batch) in enumerate(dataloader):
        if i < num_batches:
            loss = calc_loss_batch(
                model, input_batch, target_batch, device
            )
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(model, train_loader, num_batches=eval_iter, device=device)
        val_loss = calc_loss_loader(model, val_loader, num_batches=eval_iter, device=device)
    model.train()

    return train_loss, val_loss