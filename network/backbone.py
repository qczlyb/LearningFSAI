"""A configurable single-graph backbone for node representation learning."""

from collections.abc import Sequence

from torch import Tensor, nn

from .encoder import GraphEncoder
from .message_passing import MessagePassingLayer


class GraphBackbone(nn.Module):
    """Encode a directed graph and refine nodes with independent layers."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_layers: int,
        *,
        aggregation: str = "sum",
        encoder_hidden_dims: Sequence[int] = (),
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.encoder = GraphEncoder(
            node_dim, edge_dim, hidden_dim, hidden_dims=encoder_hidden_dims
        )
        self.layers = nn.ModuleList(
            MessagePassingLayer(hidden_dim, aggregation=aggregation)
            for _ in range(num_layers)
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        """Return node embeddings of shape [N, hidden_dim].

        Node attributes x have shape [N, node_dim]. Each column of the
        [2, E] index corresponds to one row of edge_attr [E, edge_dim].
        """
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if x.ndim != 2 or edge_attr.ndim != 2:
            raise ValueError("Node and edge attributes must be matrices")
        if edge_attr.size(0) != edge_index.size(1):
            raise ValueError("Expected one feature vector per edge")

        nodes, edges = self.encoder(x, edge_attr)
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edges)
        return nodes
