import time
from typing import Any

from tools.data_tools import summarize_dataset
from utils.resource_manager import ResourceManager


class SchemaAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(self, dataset: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        summary = summarize_dataset(dataset)
        schema_metadata = summary["schema_metadata"]

        result = {
            "status": "ok",
            "dataset_path": summary["dataset_path"],
            "available_modalities": {
                "transactions": summary["presence"]["transactions"],
                "users": summary["presence"]["users"],
                "locations": summary["presence"]["locations"],
                "sms": summary["presence"]["sms"],
                "mails": summary["presence"]["mails"],
                "audio": summary["presence"]["audio"],
            },
            "counts": {
                "transactions_rows": summary["transactions_rows"],
                "users": summary["users_summary"]["count"],
                "locations": summary["locations_summary"]["count"],
                "sms": summary["sms_summary"]["count"],
                "mails": summary["mails_summary"]["count"],
                "audio_files": summary["audio_files_count"],
            },
            "transaction_columns": summary["transactions_columns"],
            "schema_mapping": {
                "transactions": schema_metadata["transactions"]["mapping"],
                "users": schema_metadata["users"]["mapping"],
                "locations": schema_metadata["locations"]["mapping"],
                "sms": schema_metadata["sms"]["mapping"],
                "mails": schema_metadata["mails"]["mapping"],
            },
            "missing_standard_columns": {
                "transactions": schema_metadata["transactions"]["missing_standard_columns"],
                "users": schema_metadata["users"]["missing_standard_columns"],
                "locations": schema_metadata["locations"]["missing_standard_columns"],
                "sms": schema_metadata["sms"]["missing_standard_columns"],
                "mails": schema_metadata["mails"]["missing_standard_columns"],
            },
            "notes": self._build_notes(summary),
        }

        self.resource_manager.record_agent_time("SchemaAgent", time.time() - start)
        return result

    def _build_notes(self, summary: dict[str, Any]) -> list[str]:
        notes: list[str] = []

        if summary["presence"]["transactions"]:
            notes.append("Transactions loaded and normalized to the internal schema.")

        if summary["presence"]["users"]:
            notes.append("User data loaded and normalized for behavioral profiling.")

        if summary["presence"]["locations"]:
            notes.append("Location data loaded and normalized for geo analysis.")

        if summary["presence"]["sms"] or summary["presence"]["mails"]:
            notes.append("Communication data loaded and normalized for text analysis.")

        if summary["presence"]["audio"]:
            notes.append("Audio detected. We can skip it initially and add it later.")

        missing_tx_cols = summary["schema_metadata"]["transactions"]["missing_standard_columns"]
        if missing_tx_cols:
            notes.append(
                f"Some standard transaction fields were not mapped directly: {missing_tx_cols}"
            )

        return notes