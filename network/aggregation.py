"""Reductions over incoming messages in a directed graph."""

from torch import Tensor, nn


class NeighborhoodAggregation(nn.Module):
    """Reduce messages by destination, returning zeros for isolated nodes."""

    def __init__(self, mode: str = "sum"):
        super().__init__()
        if mode not in {"sum", "mean", "max"}:
            raise ValueError("Expected 'sum', 'mean' or 'max'")
        self.mode = mode

    def forward(self, messages: Tensor, target: Tensor, num_nodes: int) -> Tensor:
        """Reduce [E, H] messages to [N, H] using E destination indices."""
        output = messages.new_zeros((num_nodes, messages.size(-1)))
        if self.mode == "sum":
            return output.index_add_(0, target, messages)

        index = target.long().unsqueeze(-1).expand_as(messages)
        reduction = "amax" if self.mode == "max" else "mean"
        # Excluding the initial zeros preserves negative maxima and exact counts.
        return output.scatter_reduce_(0, index, messages, reduction, include_self=False)
