import time
from typing import Any

from tools.geo_tools import score_geo_risk, attach_geo_risk_to_transactions
from utils.resource_manager import ResourceManager


class GeoAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        locations = dataset["locations"]
        transactions = dataset["transactions"]

        geo_scores = score_geo_risk(locations)
        transaction_geo_scores = attach_geo_risk_to_transactions(transactions, geo_scores)

        result = {
            "status": "ok",
            "geo_scores": geo_scores,
            "transaction_geo_scores": transaction_geo_scores,
            "top_users": geo_scores.head(10).to_dict(orient="records"),
            "top_transactions": transaction_geo_scores.head(10).to_dict(orient="records"),
        }

        self.resource_manager.record_agent_time("GeoAgent", time.time() - start)
        return result