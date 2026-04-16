import time
from typing import Any

from tools.graph_tools import build_transaction_graph, score_graph_risk, summarize_graph
from utils.resource_manager import ResourceManager


class GraphAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        transactions = dataset["transactions"]
        graph = build_transaction_graph(transactions)
        graph_summary = summarize_graph(graph)
        scored_graph = score_graph_risk(transactions)

        result = {
            "status": "ok",
            "graph_summary": graph_summary,
            "scored_transactions": scored_graph,
            "top_candidates": scored_graph.head(20).to_dict(orient="records"),
        }

        self.resource_manager.record_agent_time("GraphAgent", time.time() - start)
        return result