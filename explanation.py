from torch_geometric.explain import Explainer, GraphMaskExplainer, AttentionExplainer
import torch
import sys
from pathlib import Path
from torch_geometric.data import InMemoryDataset

import torch_geometric.utils as tg_utils
import networkx as nx
import plotly.graph_objects as go
import plotly.io as pio
from Utilities.graph_utils import GraphVisualization

REPO = Path(__file__).parent
sys.path.insert(0, str(REPO))
from Utilities.gnn_models import CombinedGNN

ROOT = Path("C:\\Users\\Lovro\\Documents\\FER-25-26\\projekt\\xbee_dec_gnn\\xbee_dec_gnn\\xbee_dec_gnn\\data")

# Architecture inferred from weight shapes: CombinedGNN(GraphSAGE+GraphSAGE),
# in_channels=8, hidden=32, 5 layers, jk=cat, out=1
mids_gnn = CombinedGNN(
    architecture="GraphSAGE+GraphSAGE",
    in_channels=8,
    num_layers=5,
    out_channels=1,
    jk="cat",
    dropout=0.0,
)
checkpoint = torch.load(
    REPO / "Models" / "5udn5jrt_best_model.pth",
    map_location=torch.device("cpu"),
    weights_only=False,
)
mids_gnn.load_state_dict(checkpoint["model_state_dict"])
mids_gnn.eval()

dataset = InMemoryDataset()
dataset.load(str(ROOT / "MIDS_data.pt"))

gatlin_model = torch.load("Models/prob_model_best.pth", map_location='cpu')

graph = dataset[0]
print(graph)

x = graph.x
edge_index = graph.edge_index
print(edge_index)
print(graph.y)


# 1. Inicijalizacija explorera
explainer = Explainer(
    model=gatlin_model,
    algorithm=GraphMaskExplainer(num_layers=5, epochs=100), # 2 GraphSAGE * 5 layers each
    explanation_type='model',
    node_mask_type=None,
    edge_mask_type='object',
    model_config=dict(
        mode='binary_classification', # out_channels=1, binary per-node (in MIDS or not)
        task_level='node',
        return_type='raw',
    ),
)

explainer_gat = Explainer(
    model=gatlin_model,
    algorithm=AttentionExplainer(),
    explanation_type='model',
    node_mask_type=None,
    edge_mask_type='object',
    model_config=dict(
        mode='binary_classification',
        task_level='node',
        return_type='raw',
    ),
)

print("hello22")
# 2. Generiranje objašnjenja za specifičan graf
# Recimo da želiš objasniti zašto je čvor 5 u MIDS-u
explanation = explainer_gat(x, edge_index, index=1)
print("hello2")

# 3. Rezultat
print(explanation.edge_mask) # Ovo će ti dati važnost svakog brida


def visualize_mids_explanation(data, model, explanation, graph_idx=0):
    """
    Draw the graph with:
      - node color encoding prediction vs ground truth
          green  = correct MIDS (TP)
          red    = false positive (FP)
          orange = missed MIDS node (FN)
          gray   = correct non-MIDS (TN)
      - edge width/color proportional to explainer edge_mask importance
      - hover tooltip showing node index, prediction, ground truth, and logit
    """
    pio.renderers.default = "browser"

    # Forward pass to get per-node predictions
    with torch.no_grad():
        logits = model(data.x, data.edge_index).squeeze()
    pred = (logits > 0).int()

    # Ground truth — handle both 1-D and padded 2-D label tensors
    y = data.y
    if y.dim() > 1:
        valid_cols = (y != -1).all(dim=0)
        y = y[:, valid_cols.nonzero(as_tuple=True)[0][0]]
    y = y.int()

    # Convert to NetworkX undirected graph
    G = tg_utils.to_networkx(data, to_undirected=True)
    nodes = list(G.nodes())

    # Node colors
    color_map = {
        (1, 1): '#2ecc71',  # TP — in MIDS, correctly predicted
        (1, 0): '#e74c3c',  # FP — predicted MIDS, should not be
        (0, 1): '#f39c12',  # FN — in MIDS, missed by model
        (0, 0): '#bdc3c7',  # TN — not in MIDS, correctly excluded
    }
    node_colors = {i: color_map[(pred[i].item(), y[i].item())] for i in nodes}

    # Edge importance from explainer — average the two directed values per undirected edge
    edge_mask_np = explanation.edge_mask.detach().numpy()
    ei = data.edge_index.numpy()
    edge_mask_dict = {(int(ei[0, k]), int(ei[1, k])): edge_mask_np[k] for k in range(ei.shape[1])}

    max_mask = edge_mask_np.max() if edge_mask_np.max() > 0 else 1.0
    edge_widths, edge_colors = {}, {}
    for u, v in G.edges():
        m = (edge_mask_dict.get((u, v), 0.0) + edge_mask_dict.get((v, u), 0.0)) / 2.0
        norm = m / max_mask
        edge_widths[(u, v)] = 1.0 + 7.0 * norm
        intensity = int(200 * (1.0 - norm))
        edge_colors[(u, v)] = f'rgb({intensity},{intensity},255)'

    # Build figure via GraphVisualization
    pos = nx.spring_layout(G, seed=42)
    vis = GraphVisualization(
        G, pos,
        node_text={i: str(i) for i in nodes},
        node_color=node_colors,
        node_size=16,
        node_border_width=2,
        node_border_color='#333333',
        edge_width=edge_widths,
        edge_color=edge_colors,
    )
    fig = vis.create_figure(
        showlabel=True,
        title=f"MIDS Prediction + Explainer Edge Importance  |  graph {graph_idx}",
    )

    # Enrich the node trace with per-node hover info via customdata + hovertemplate
    custom = [[pred[i].item(), y[i].item(), round(logits[i].item(), 3)] for i in nodes]
    node_trace = fig.data[-1]
    node_trace.customdata = custom
    node_trace.hovertemplate = (
        "<b>Node %{text}</b><br>"
        "Predicted: %{customdata[0]}<br>"
        "True label: %{customdata[1]}<br>"
        "Logit: %{customdata[2]}"
        "<extra></extra>"
    )

    # Legend traces (dummy scatter for color key)
    legend = [
        ("Correct MIDS (TP)", '#2ecc71'),
        ("False positive (FP)", '#e74c3c'),
        ("Missed MIDS node (FN)", '#f39c12'),
        ("Correct non-MIDS (TN)", '#bdc3c7'),
    ]
    for label, color in legend:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(size=10, color=color),
            name=label, showlegend=True,
        ))
    fig.update_layout(showlegend=True)

    fig.show()
    return fig


visualize_mids_explanation(graph, gatlin_model, explanation, graph_idx=0)