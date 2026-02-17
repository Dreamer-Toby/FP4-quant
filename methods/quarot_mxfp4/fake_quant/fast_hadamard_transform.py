import math
import torch


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hadamard_transform(x: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
    """
    Pure PyTorch fallback for fast_hadamard_transform.hadamard_transform.
    Applies Walsh-Hadamard transform on the last dimension.
    """
    n = x.shape[-1]
    if not _is_power_of_two(n):
        raise ValueError(f"Hadamard transform requires power-of-two last dimension, got {n}")

    y = x
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        y = y.reshape(*y.shape[:-3], -1)
        h *= 2

    if isinstance(scale, torch.Tensor):
        return y * scale.to(y)
    return y * float(scale)

