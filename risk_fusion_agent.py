import time
from typing import Any

import pandas as pd

from utils.resource_manager import ResourceManager


class RiskFusionAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(
        self,
        dataset: dict[str, Any],
        transaction_result: dict[str, Any],
        graph_result: dict[str, Any],
        geo_result: dict[str, Any],
        communication_result: dict[str, Any],
    ) -> dict[str, Any]:
        start = time.time()

        base_tx = dataset["transactions"][["transaction_id", "sender_id", "recipient_id", "amount"]].copy()
        base_tx["amount"] = pd.to_numeric(base_tx["amount"], errors="coerce").fillna(0.0)

        tx_scores = transaction_result["scored_transactions"][
            ["transaction_id", "transaction_risk_score", "economic_risk_score"]
        ].copy()

        graph_scores = graph_result["scored_transactions"][
            ["transaction_id", "graph_risk_score"]
        ].copy()

        geo_scores = geo_result["transaction_geo_scores"][
            ["transaction_id", "geo_risk_score"]
        ].copy()

        text_scores = communication_result["transaction_text_scores"][
            ["transaction_id", "text_risk_score"]
        ].copy()

        fused = base_tx.merge(tx_scores, on="transaction_id", how="left")
        fused = fused.merge(graph_scores, on="transaction_id", how="left")
        fused = fused.merge(geo_scores, on="transaction_id", how="left")
        fused = fused.merge(text_scores, on="transaction_id", how="left")

        for col in [
            "transaction_risk_score",
            "economic_risk_score",
            "graph_risk_score",
            "geo_risk_score",
            "text_risk_score",
        ]:
            if col in fused.columns:
                fused[col] = fused[col].fillna(0.0)

        # Final fused score
        fused["final_risk_score"] = (
            0.40 * fused["transaction_risk_score"]
            + 0.25 * fused["graph_risk_score"]
            + 0.20 * fused["geo_risk_score"]
            + 0.15 * fused["text_risk_score"]
        )

        # Economic priority score
        fused["final_economic_score"] = fused["final_risk_score"] * fused["amount"]

        # Helpful ranking fields
        fused["high_value_flag"] = (fused["amount"] >= fused["amount"].quantile(0.90)).astype(int)

        fused = fused.sort_values(
            ["final_economic_score", "final_risk_score"],
            ascending=[False, False]
        ).reset_index(drop=True)

        result = {
            "status": "ok",
            "fused_scores": fused,
            "top_candidates": fused.head(25).to_dict(orient="records"),
            "summary": {
                "num_transactions": int(len(fused)),
                "avg_final_risk_score": float(fused["final_risk_score"].mean()) if len(fused) else 0.0,
                "max_final_risk_score": float(fused["final_risk_score"].max()) if len(fused) else 0.0,
            },
        }

        self.resource_manager.record_agent_time("RiskFusionAgent", time.time() - start)
        return result