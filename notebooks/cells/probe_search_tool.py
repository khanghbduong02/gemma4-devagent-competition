# Free probe, no vLLM and no agent run. Run after the graph test cell (needs
# `tasks`, `DATA_DIR`, GRAPH_DIR, EMBEDDINGS_DIR). Question: why does the
# search_similar_code tool return nothing, and which query form works?
from swegemma import graph as sg

t0 = tasks[0]  # noqa: F821
g = sg.get_graph(repo_name=t0.repo, graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR,  # noqa: F821
                 base_commit=t0.base_commit)
nodes = list(g.nodes())
print(f"{t0.repo}: {len(nodes)} nodes. Sample node keys:")
for n in nodes[:6]:
    print("  ", repr(n))

# pick a real node that has a dotted name, then try different query forms
target = next(n for n in nodes if "fastapi.routing.APIRouter" in n and n.count(".") == 2) \
    if t0.repo == "fastapi/fastapi" else nodes[len(nodes) // 2]
short = target.split(";")[-1]
forms = {
    "full key (with repo prefix)": target,
    "dotted name (no prefix)": short,
    "last segment only": short.split(".")[-1],
    "last two segments": ".".join(short.split(".")[-2:]),
}
for label, q in forms.items():
    try:
        res = sg.get_similar_nodes(node=q, repo_name=t0.repo, k=3, graph=g,  # noqa: F821
                                   graph_dir=GRAPH_DIR, embeddings_dir=EMBEDDINGS_DIR,  # noqa: F821
                                   base_commit=t0.base_commit)
        print(f"{label:<30} {q!r:<60} -> {len(res)} results")
    except Exception as e:  # noqa: BLE001
        print(f"{label:<30} {q!r:<60} -> ERROR {type(e).__name__}: {str(e)[:100]}")