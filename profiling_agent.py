import time
from typing import Any

from tools.fraud_tools import build_sender_profiles
from utils.resource_manager import ResourceManager


class ProfilingAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        transactions = dataset["transactions"]
        sender_profiles = build_sender_profiles(transactions)

        result = {
            "status": "ok",
            "sender_profiles": sender_profiles,
            "profile_summary": {
                "num_senders": int(len(sender_profiles)),
                "columns": list(sender_profiles.columns),
            },
        }

        self.resource_manager.record_agent_time("ProfilingAgent", time.time() - start)
        return result