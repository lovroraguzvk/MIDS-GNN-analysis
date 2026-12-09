import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from pathlib import Path
from torch_geometric.data import InMemoryDataset
from torch_geometric.explain import Explainer, CaptumExplainer
from torch_geometric.utils import to_networkx

from torch_geometric.data import Batch
from Utilities.gnn_models import GNNWrapper
from Utilities.mids_utils import check_MIDS_batch

REPO = Path(__file__).parent
ROOT = Path("C:/Users/Lovro/Documents/FER-25-26/projekt/xbee_dec_gnn/xbee_dec_gnn/xbee_dec_gnn/data")

ckpt = torch.load(REPO / "Models" / "MIDS_model_1.pth", map_location="cpu", weights_only=False)
model = GNNWrapper(**ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()
print("Model config:", ckpt["config"])

dataset = InMemoryDataset()
dataset.load(str(ROOT / "MIDS_data.pt"))

GRAPH_IDX = 5
graph = dataset[GRAPH_IDX]
x = graph.x
edge_index = graph.edge_index
num_nodes = x.shape[0]

y_true = graph.y[:, 0].int()

print(f"\nGraph {GRAPH_IDX}: {num_nodes} nodes, {edge_index.shape[1]} directed edges")
print(f"True MIDS labels : {y_true.tolist()}")

with torch.no_grad():
    logits = model(x, edge_index).squeeze(-1)
pred = (logits > 0).int()
print(f"Pred MIDS label: {pred.tolist()}")

batch = Batch.from_data_list([graph])
is_valid = check_MIDS_batch(batch, pred).item()
print(f"Valid MIDS: {is_valid}")

feature_names = ["degree", "degree_centrality", "random (x)", "random (y)",
                 "avg_neighbor_degree", "closeness_centrality", "number_of_nodes", "graph_density"]

explainer = Explainer(
    model=model,
    algorithm=CaptumExplainer("IntegratedGradients"),
    explanation_type="model",
    node_mask_type="attributes",
    edge_mask_type=None,
    model_config=dict(
        mode="binary_classification",
        task_level="node",
        return_type="probs",
    ),
)

# Run explainer for every node and collect each node's own feature attributions
print("\nRunning explainer for all nodes...")
feat_matrix = np.zeros((num_nodes, x.shape[1]))
for i in range(num_nodes):
    expl = explainer(x, edge_index, index=i)
    feat_matrix[i] = expl.node_mask[i].detach().numpy()

print("\nNode feature importances (all nodes):")
for i in range(num_nodes):
    vals_str = "  ".join(f"{v:+.3f}" for v in feat_matrix[i])
    print(f"  Node {i}: {vals_str}")

MIDS_COLOR = "#e67e22"
NON_MIDS_COLOR = "#3498db"

G = to_networkx(graph, to_undirected=True)
pos = nx.spring_layout(G, seed=42)
nodes = list(G.nodes())
node_color_list = [MIDS_COLOR if pred[i].item() == 1 else NON_MIDS_COLOR for i in nodes]

# Node size scaled by mean absolute feature importance across all nodes
importance_per_node = np.abs(feat_matrix).mean(axis=1)
max_imp = importance_per_node.max() if importance_per_node.max() > 0 else 1.0
node_sizes = [400 + 600 * (importance_per_node[i] / max_imp) for i in nodes]

fig, axes = plt.subplots(1, 2, figsize=(16, max(5, num_nodes * 0.5 + 2)))

# Left: graph with predictions, node size = mean attribution magnitude
ax = axes[0]
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4, width=1.5)
nx.draw_networkx_nodes(G, pos, node_color=node_color_list, node_size=node_sizes, ax=ax)
nx.draw_networkx_labels(G, pos, labels={i: str(i) for i in nodes}, ax=ax,
                        font_size=9, font_weight="bold")
ax.set_title(f"Graph {GRAPH_IDX}  |  Predictions\nNode size = mean |attribution|", fontsize=10)
ax.axis("off")
legend_handles = [
    mpatches.Patch(color=MIDS_COLOR, label="Predicted MIDS"),
    mpatches.Patch(color=NON_MIDS_COLOR, label="Predicted NOT MIDS"),
]
ax.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.9)

# Right: heatmap — rows = nodes, columns = features, color = attribution
ax2 = axes[1]
vmax = np.abs(feat_matrix).max()
im = ax2.imshow(feat_matrix, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)

ax2.set_xticks(range(len(feature_names)))
ax2.set_xticklabels(feature_names, rotation=35, ha="right", fontsize=8)
ax2.set_yticks(range(num_nodes))
ax2.set_yticklabels([f"Node {i}" for i in range(num_nodes)], fontsize=9)

# Color y-tick labels to match MIDS/non-MIDS prediction
for i, label in enumerate(ax2.get_yticklabels()):
    label.set_color(MIDS_COLOR if pred[i].item() == 1 else NON_MIDS_COLOR)

# Annotate each cell with its value
for i in range(num_nodes):
    for j in range(len(feature_names)):
        ax2.text(j, i, f"{feat_matrix[i, j]:.2f}", ha="center", va="center",
                 fontsize=6, color="black")

plt.colorbar(im, ax=ax2, label="Integrated Gradient attribution", shrink=0.8)
ax2.set_title("Feature importances per node  (IntegratedGradients)\n"
              "Orange label = MIDS, Blue label = not MIDS", fontsize=10)

plt.tight_layout()
plt.savefig("captum_output.png", dpi=150, bbox_inches="tight")
print("\nSaved to captum_output.png")
plt.show()
