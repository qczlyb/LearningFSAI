"""One round of directed message passing with fixed edge embeddings."""

import torch
from torch import Tensor, nn

from .aggregation import NeighborhoodAggregation
from .mlp import MLP


class MessagePassingLayer(nn.Module):
    """Build edge messages, aggregate by target and update each node."""

    def __init__(self, hidden_dim: int, *, aggregation: str = "sum"):
        super().__init__()
        self.message = MLP(3 * hidden_dim, (hidden_dim,), hidden_dim)
        self.aggregate = NeighborhoodAggregation(aggregation)
        self.update = MLP(2 * hidden_dim, (hidden_dim,), hidden_dim)

    def forward(self, nodes: Tensor, edge_index: Tensor, edges: Tensor) -> Tensor:
        """Each column of edge_index is a directed (source, target) pair."""
        source, target = edge_index
        inputs = torch.cat((nodes[source], nodes[target], edges), dim=-1)
        messages = self.message(inputs)
        incoming = self.aggregate(messages, target, nodes.size(0))
        return nodes + self.update(torch.cat((nodes, incoming), dim=-1))
