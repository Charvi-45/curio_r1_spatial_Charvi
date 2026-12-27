from pathlib import Path
import sys
import json
import networkx as nx
import matplotlib.pyplot as plt

sys.path.insert(0, "starter")

from world_model import WorldModel

with open("observations.jsonl") as f:
    obs = [json.loads(line) for line in f]

wm = WorldModel()

# Process the first 10 observations
for observation in obs:
    wm.update_world_model(observation)

# Retrieve the room graph
G = wm.graph

pos = nx.spring_layout(G, seed=42)

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color="lightblue",
    node_size=2000,
    font_size=12,
    edge_color="gray",
    width=2
)

plt.title("World Map After Observations 0–9")
out = Path(__file__).resolve().parent / "outputs" / "visual"
out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "map_first_10_legacy.png", dpi=300)
print("Rooms:", list(G.nodes))
print("Connections:", list(G.edges))

print(json.dumps(wm.unverified_connections(), indent=2))
plt.show()