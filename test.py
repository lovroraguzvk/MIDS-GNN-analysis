import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from pathlib import Path
from torch_geometric.data import InMemoryDataset
from torch_geometric.explain import Explainer, GraphMaskExplainer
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

GRAPH_IDX = 190
graph = dataset[GRAPH_IDX]
x = graph.x
edge_index = graph.edge_index

y_true = graph.y[:, 0].int()

print(f"\nGraph {GRAPH_IDX}: {x.shape[0]} nodes, {edge_index.shape[1]} directed edges")
print(f"True MIDS labels : {y_true.tolist()}")

with torch.no_grad():
    logits = model(x, edge_index).squeeze(-1)
pred = (logits > 0).int()
print(f"Pred MIDS label: {pred.tolist()}")

batch = Batch.from_data_list([graph])
is_valid = check_MIDS_batch(batch, pred).item()
print(f"Valid MIDS: {is_valid}")


NUM_LAYERS = ckpt["config"]["num_layers"]  # 5

explainer = Explainer(
    model=model,
    algorithm=GraphMaskExplainer(num_layers=NUM_LAYERS, epochs=200),
    explanation_type="model",
    node_mask_type=None,
    edge_mask_type="object",
    model_config=dict(
        mode="binary_classification",
        task_level="node",
        return_type="raw",
    ),
)

explain_node = 6
explanation = explainer(x, edge_index, index=explain_node)
edge_mask = explanation.edge_mask.detach().numpy()
print(edge_mask)






MIDS_COLOR = "#e67e22"      # orange – in MIDS (true label)
NON_MIDS_COLOR = "#3498db"  # blue   – not in MIDS (true label)

G = to_networkx(graph, to_undirected=True)
pos = nx.spring_layout(G, seed=42)
nodes = list(G.nodes())

node_color_list = [MIDS_COLOR if pred[i].item() == 1 else NON_MIDS_COLOR for i in nodes]

# Map directed edge masks → undirected, averaging both directions
ei = edge_index.numpy()
directed = {(int(ei[0, k]), int(ei[1, k])): edge_mask[k] for k in range(ei.shape[1])}
max_mask = edge_mask.max() if edge_mask.max() > 0 else 1.0

undirected_edges = list(G.edges())
edge_widths = []
edge_rgba = []
for u, v in undirected_edges:
    m = (directed.get((u, v), 0.0) + directed.get((v, u), 0.0)) / 2.0
    norm = float(m / max_mask)
    edge_widths.append(0.8 + 5.5 * norm)
    fade = 1.0 - 0.75 * norm
    edge_rgba.append((fade, fade, 1.0, 0.85))

fig, ax = plt.subplots(figsize=(8, 6))

nx.draw_networkx_edges(
    G, pos, edgelist=undirected_edges,
    width=edge_widths, edge_color=edge_rgba,
    ax=ax, arrows=False,
)
nx.draw_networkx_nodes(G, pos, node_color=node_color_list, node_size=700, ax=ax)
nx.draw_networkx_nodes(
    G, pos, nodelist=[explain_node],
    node_color="none", node_size=850,
    linewidths=3, edgecolors="black", ax=ax,
)
node_labels = {i: str(i) for i in nodes}
nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax, font_size=9, font_weight="bold")

sm = plt.cm.ScalarMappable(cmap=plt.cm.Blues, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Edge importance (normalised)", fontsize=9)

legend_handles = [
    mpatches.Patch(color=MIDS_COLOR, label="Predicted MIDS"),
    mpatches.Patch(color=NON_MIDS_COLOR, label="Predicted NOT MIDS"),
    mpatches.Patch(color="white", edgecolor="black", linewidth=2,
                   label=f"Explained node (node {explain_node})"),
]
ax.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.9)

ax.set_title(
    f"Graph {GRAPH_IDX}  |  GraphMaskExplainer for node {explain_node}\n"
    f"Edge blue intensity = importance",
    fontsize=10,
)
ax.axis("off")
plt.tight_layout()
plt.savefig("explanation_output.png", dpi=150, bbox_inches="tight")
print("\nSaved to explanation_output.png")
plt.show()
