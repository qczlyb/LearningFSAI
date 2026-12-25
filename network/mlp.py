"""Pointwise transformations for node and edge features."""

from collections.abc import Sequence

from torch import nn


class MLP(nn.Sequential):
    """Apply a linear map at each stage and ReLU after each hidden stage."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int):
        widths = (in_dim, *hidden_dims, out_dim)
        if any(width < 1 for width in widths):
            raise ValueError("Feature dimensions must be positive")

        layers = []
        for index, (left, right) in enumerate(zip(widths, widths[1:])):
            if index:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(left, right))
        super().__init__(*layers)
