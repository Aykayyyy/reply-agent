import time
from typing import Any

from tools.communication_tools import (
    attach_text_risk_to_transactions,
    combine_sms_and_mails,
    score_users_from_messages,
)
from utils.resource_manager import ResourceManager


class CommunicationAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        sms = dataset["sms"]
        mails = dataset["mails"]
        transactions = dataset["transactions"]

        combined_messages = combine_sms_and_mails(sms, mails)
        user_scores = score_users_from_messages(combined_messages)
        transaction_text_scores = attach_text_risk_to_transactions(transactions, user_scores)

        result = {
            "status": "ok",
            "messages_scored": combined_messages,
            "user_scores": user_scores,
            "transaction_text_scores": transaction_text_scores,
            "top_messages": combined_messages.head(10).to_dict(orient="records"),
            "top_users": user_scores.head(10).to_dict(orient="records"),
            "top_transactions": transaction_text_scores.head(10).to_dict(orient="records"),
        }

        self.resource_manager.record_agent_time("CommunicationAgent", time.time() - start)
        return result