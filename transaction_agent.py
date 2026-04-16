import time
from typing import Any

from tools.fraud_tools import build_transaction_features, compute_transaction_risk_scores
from utils.resource_manager import ResourceManager


class TransactionAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any], profiling_result: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        transactions = dataset["transactions"]

        feature_df = build_transaction_features(transactions)
        scored_df = compute_transaction_risk_scores(feature_df)

        top_candidates = scored_df.head(20).to_dict(orient="records")

        result = {
            "status": "ok",
            "features": feature_df,
            "scored_transactions": scored_df,
            "top_candidates": top_candidates,
        }

        self.resource_manager.record_agent_time("TransactionAgent", time.time() - start)
        return result