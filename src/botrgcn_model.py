"""
BotRGCN Model Implementation — Enhanced Hybrid Version.

Combines Relational Graph Convolutional Network (RGCN) with an MLP feature
branch for robust bot detection, even when graph connectivity is sparse.

Key design:
  - Feature MLP branch processes node features independently (like RF/SVM)
  - RGCN branch extracts graph-structural patterns from relations
  - Both branches are fused via learned gating for final classification
  - Residual connections + LayerNorm for deep stability

Architecture:
    ┌─────────────────────────────────────────────┐
    │               Input (390-dim)               │
    │           ┌──────────┴──────────┐           │
    │     MLP Branch             RGCN Branch      │
    │   390→256→256            390→256             │
    │                     RGCN-1 (256→256)+res     │
    │                     RGCN-2 (256→256)+res     │
    │           └──────────┬──────────┘           │
    │        Gate-Fused Concat (512→256)           │
    │               Classifier (256→2)             │
    └─────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, GCNConv


class BotRGCN(nn.Module):
    """
    Hybrid Relational GCN + MLP model for bot detection.

    Combines feature-level MLP with graph-level RGCN to leverage both
    rich user features and network structure, even when graph edges are sparse.

    Args:
        in_channels: Dimension of input user features
        hidden_channels: Hidden layer dimension (default: 256)
        out_channels: Number of output classes (default: 2)
        num_relations: Number of edge relation types
        dropout: Dropout probability
        num_layers: Number of RGCN layers
    """

    def __init__(self, in_channels: int, hidden_channels: int = 256,
                 out_channels: int = 2, num_relations: int = 4,
                 dropout: float = 0.5, num_layers: int = 2):
        super(BotRGCN, self).__init__()

        self.dropout = dropout
        self.num_layers = num_layers

        # ── MLP Feature Branch (processes features independently) ──
        self.mlp_branch = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.PReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.PReLU(),
        )

        # ── RGCN Branch (extracts relational/structural patterns) ──
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.BatchNorm1d(hidden_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(
                RGCNConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    num_relations=num_relations,
                    num_bases=min(num_relations, 4),
                )
            )
            self.norms.append(nn.BatchNorm1d(hidden_channels))
            self.acts.append(nn.PReLU())

        # ── Gating mechanism to fuse MLP + RGCN branches ──
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Sigmoid(),
        )

        # ── Classifier Head ──
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.PReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def forward(self, x, edge_index, edge_type):
        """
        Forward pass.

        Args:
            x: Node feature matrix [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_type: Relation type for each edge [num_edges]

        Returns:
            Log-softmax probabilities [num_nodes, 2]
        """
        # ── MLP Branch ──
        mlp_out = self.mlp_branch(x)  # [N, hidden]

        # ── RGCN Branch ──
        h = self.input_proj(x)
        h = self.input_norm(h)
        h = F.prelu(h, torch.tensor(0.25).to(h.device))

        for i in range(self.num_layers):
            residual = h
            h = self.convs[i](h, edge_index, edge_type)
            h = self.norms[i](h)
            h = self.acts[i](h)
            h = h + residual  # residual connection
            if i < self.num_layers - 1:
                h = F.dropout(h, p=self.dropout, training=self.training)

        # ── Gated Fusion ──
        concat = torch.cat([mlp_out, h], dim=1)         # [N, hidden*2]
        gate_weight = self.gate(concat)                   # [N, hidden] ∈ [0,1]
        fused = gate_weight * h + (1.0 - gate_weight) * mlp_out  # [N, hidden]

        # ── Classify ──
        out = self.classifier(fused)
        return F.log_softmax(out, dim=1)


class GCNBaseline(nn.Module):
    """
    Standard GCN baseline model for comparison.

    Uses homogeneous graph (ignores edge types) with similar capacity
    to BotRGCN for fair comparison.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 256,
                 out_channels: int = 2, dropout: float = 0.3):
        super(GCNBaseline, self).__init__()

        self.dropout = dropout

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        self.conv2 = GCNConv(hidden_channels, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.linear = nn.Linear(128, out_channels)

    def forward(self, x, edge_index):
        """Forward pass for homogeneous GCN."""
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.linear(x)
        return F.log_softmax(x, dim=1)
