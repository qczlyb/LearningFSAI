"""Independent projections for node and edge attributes."""

from collections.abc import Sequence

from torch import Tensor, nn

from .mlp import MLP


class GraphEncoder(nn.Module):
    """Map node and edge attributes to the same width with separate weights.

    An empty sequence of intermediate widths gives linear projections.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        *,
        hidden_dims: Sequence[int] = (),
    ):
        super().__init__()
        self.node_encoder = MLP(node_dim, hidden_dims, hidden_dim)
        self.edge_encoder = MLP(edge_dim, hidden_dims, hidden_dim)

    def forward(self, x: Tensor, edge_attr: Tensor) -> tuple[Tensor, Tensor]:
        """Return node and edge embeddings in the original row order."""
        return self.node_encoder(x), self.edge_encoder(edge_attr)
