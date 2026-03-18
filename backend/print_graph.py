#!/usr/bin/env python
"""
Print the agent graph (nodes and edges) for the AgenticChat workflow.
- Attempts to introspect the compiled LangGraph if available.
- Falls back to the statically known topology used in _build_graph.

Usage:
    python backend/print_graph.py
    python backend/print_graph.py --json
    python backend/print_graph.py --png backend/graph.png [--layout spring|kamada|circular]
"""
from __future__ import annotations
from dotenv import load_dotenv

# Load environment variables first before importing other modules
load_dotenv()

import json
import os
import sys
from typing import Any, Dict, List, Tuple

try:
    import networkx as nx  # type: ignore
    import matplotlib
    matplotlib.use("Agg")  # headless backend
    import matplotlib.pyplot as plt  # type: ignore
    HAS_DRAW_DEPS = True
except Exception:
    HAS_DRAW_DEPS = False

# Ensure this script works when run from repo root or backend/
THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from app.services.agent_graph import AgenticChat  # type: ignore


def try_introspect_graph(agent: AgenticChat) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Best-effort introspection of the compiled graph.
    Returns (nodes, edges). If not available, returns empty lists.
    """
    g = getattr(agent, "graph", None)
    if g is None:
        return [], []

    # Try common attributes that may hold a networkx DiGraph
    candidates = [
        getattr(g, "graph", None),
        getattr(g, "_graph", None),
        getattr(g, "dag", None),
        getattr(g, "_dag", None),
        getattr(g, "nx", None),
        getattr(g, "_nx", None),
    ]
    for obj in candidates:
        if obj is None:
            continue
        # networkx-like API: nodes / nodes() and edges / edges()
        try:
            nodes = list(obj.nodes() if callable(getattr(obj, "nodes", None)) else obj.nodes)  # type: ignore
            edges_iter = obj.edges() if callable(getattr(obj, "edges", None)) else obj.edges  # type: ignore
            edges = list(edges_iter)  # type: ignore
            # Normalize node names to strings
            nodes_s = [str(n) for n in nodes]
            edges_s = [(str(u), str(v)) for (u, v) in edges]
            return nodes_s, edges_s
        except Exception:
            continue

    # Some compiled apps may have a get_graph() helper
    for name in ("get_graph", "get_dag", "to_networkx"):
        fn = getattr(g, name, None)
        if callable(fn):
            try:
                obj = fn()
                nodes = list(obj.nodes())  # type: ignore
                edges = list(obj.edges())  # type: ignore
                nodes_s = [str(n) for n in nodes]
                edges_s = [(str(u), str(v)) for (u, v) in edges]
                return nodes_s, edges_s
            except Exception:
                continue

    return [], []


def fallback_topology() -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return the statically known nodes and edges from _build_graph.
    This reflects the intended topology and preserves behavior in environments
    without LangGraph/networkx installed.
    """
    nodes = [
        "intent_router",
        "slot_filler",
        "answer_qa",
        "help",
        "review_dispatcher",
        "approve_loop",
        "reject_loop",
        "edit_loop",
        "comment_validation",
        "END",
    ]
    edges = [
        # Conditional from intent_router
        ("intent_router", "slot_filler"),
        ("intent_router", "review_dispatcher"),
        ("intent_router", "answer_qa"),
        ("intent_router", "help"),
        # Conditional from review_dispatcher
        ("review_dispatcher", "comment_validation"),
        ("review_dispatcher", "approve_loop"),
        ("review_dispatcher", "reject_loop"),
        ("review_dispatcher", "edit_loop"),
        # Terminal edges
        ("comment_validation", "END"),
        ("approve_loop", "END"),
        ("reject_loop", "END"),
        ("edit_loop", "END"),
        ("slot_filler", "END"),
        ("answer_qa", "END"),
        ("help", "END"),
    ]
    return nodes, edges


def draw_graph_png(nodes: List[str], edges: List[Tuple[str, str]], out_path: str, layout: str = "spring") -> None:
    if not HAS_DRAW_DEPS:
        raise RuntimeError("Drawing dependencies not installed. Please install 'networkx' and 'matplotlib'.")

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n)
    for u, v in edges:
        G.add_edge(u, v)

    # Categories for styling
    review_nodes = {"review_dispatcher", "approve_loop", "reject_loop", "edit_loop", "comment_validation"}
    terminal_nodes = {"END"}
    qa_nodes = {"answer_qa"}
    create_nodes = {"slot_filler"}
    help_nodes = {"help"}
    router_nodes = {"intent_router"}

    node_colors = []
    node_sizes = []
    for n in G.nodes:
        if n in router_nodes:
            node_colors.append("#1f77b4")  # blue
            node_sizes.append(2100)
        elif n in review_nodes:
            # distinct color for dispatcher vs loops
            node_colors.append("#ff7f0e" if n == "review_dispatcher" else "#f2c12e")
            node_sizes.append(1900 if n == "review_dispatcher" else 1600)
        elif n in terminal_nodes:
            node_colors.append("#7f7f7f")  # grey
            node_sizes.append(1200)
        elif n in qa_nodes:
            node_colors.append("#2ca02c")  # green
            node_sizes.append(1500)
        elif n in create_nodes:
            node_colors.append("#17becf")  # teal
            node_sizes.append(1500)
        elif n in help_nodes:
            node_colors.append("#9467bd")  # purple
            node_sizes.append(1400)
        else:
            node_colors.append("#aec7e8")  # default light blue
            node_sizes.append(1400)

    # Choose layout
    if layout == "kamada":
        pos = nx.kamada_kawai_layout(G)
    elif layout == "circular":
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 7), dpi=180)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, linewidths=1.2, edgecolors="#333333")

    # Style edges: dashed for terminal, solid otherwise; arrows for direction
    edge_colors = []
    styles = []
    for u, v in G.edges:
        if v in terminal_nodes:
            edge_colors.append("#7f7f7f")
            styles.append("dashed")
        else:
            edge_colors.append("#555555")
            # make conditional routes visually distinct (from intent_router/review_dispatcher)
            styles.append("dotted" if u in {"intent_router", "review_dispatcher"} else "solid")

    # Matplotlib doesn't support multiple styles in one call directly; draw in groups
    def draw_edges_with_style(style: str):
        idxs = [i for i, s in enumerate(styles) if s == style]
        if not idxs:
            return
        e = [list(G.edges)[i] for i in idxs]
        c = [edge_colors[i] for i in idxs]
        nx.draw_networkx_edges(G, pos, edgelist=e, edge_color=c, style=style, arrows=True, arrowstyle="-|>", arrowsize=14, width=1.6)

    for s in ("solid", "dashed", "dotted"):
        draw_edges_with_style(s)

    nx.draw_networkx_labels(G, pos, font_size=9, font_color="#111111")

    # Legend-like annotation
    plt.title("AgenticChat Workflow Graph", fontsize=12)
    plt.axis("off")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main(argv: List[str]) -> int:
    as_json = "--json" in argv
    out_png: str | None = None
    layout = "spring"

    if "--png" in argv:
        try:
            idx = argv.index("--png")
            out_png = argv[idx + 1]
        except Exception:
            print("Error: --png requires an output path, e.g. --png backend/graph.png", file=sys.stderr)
            return 2
    if "--layout" in argv:
        try:
            idx = argv.index("--layout")
            layout = argv[idx + 1]
        except Exception:
            print("Error: --layout requires one of: spring|kamada|circular", file=sys.stderr)
            return 2

    agent = AgenticChat()
    nodes, edges = try_introspect_graph(agent)
    if not nodes and not edges:
        nodes, edges = fallback_topology()

    if as_json:
        print(json.dumps({"nodes": nodes, "edges": edges}, indent=2))
        # If both --json and --png were given, continue to also render
        if not out_png:
            return 0

    # Pretty print
    print("Graph nodes:")
    for n in nodes:
        print(f"  - {n}")

    print("\nGraph edges:")
    for u, v in edges:
        print(f"  {u} -> {v}")

    # Helpful hint for conditional routes
    print("\nNotes:")
    print("  • Edges from intent_router and review_dispatcher are conditional based on state.")
    print("  • END denotes terminal state in the graph.")

    if out_png:
        try:
            draw_graph_png(nodes, edges, out_png, layout=layout)
            print(f"\nSaved PNG to: {out_png}")
        except RuntimeError as e:
            print(f"\nCould not render PNG: {e}")
            print("Install deps with: pip install networkx matplotlib")
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
