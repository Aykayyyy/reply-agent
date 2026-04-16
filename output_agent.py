import time
from pathlib import Path
from typing import Any

from tools.output_tools import (
    select_final_transactions,
    validate_output_selection,
    write_output_file,
)
from utils.config import settings
from utils.resource_manager import ResourceManager


class OutputAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def run(
        self,
        dataset: dict[str, Any],
        fusion_result: dict[str, Any],
        dataset_name: str,
    ) -> dict[str, Any]:
        start = time.time()

        fused_scores = fusion_result["fused_scores"]
        all_transactions = dataset["transactions"]

        selected = select_final_transactions(
            fused_scores=fused_scores,
            min_count=5,
            max_fraction=0.25,
        )

        validation = validate_output_selection(selected, all_transactions)

        safe_name = (
            dataset_name.replace("\\", "_")
            .replace("/", "_")
            .replace(" ", "_")
            .replace("-", "_")
        )

        output_path = str(Path(settings.output_dir) / f"{safe_name}_fraud_ids.txt")
        written_file = write_output_file(selected, output_path)

        result = {
            "status": "ok",
            "selected_transactions": selected,
            "validation": validation,
            "output_file": written_file,
            "top_output_candidates": selected.head(20).to_dict(orient="records"),
        }

        self.resource_manager.record_agent_time("OutputAgent", time.time() - start)
        return result