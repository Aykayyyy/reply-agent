import time
from typing import Any

from utils.resource_manager import ResourceManager


class OrchestratorAgent:
    """
    Lightweight orchestrator for the fraud system.

    For now, this is a structured controller that:
    - inspects schema output
    - decides which agents should run
    - runs them in sequence
    - returns one consolidated result

    Later, we can upgrade this class to call an LLM through OpenRouter
    so that it becomes the true reasoning/orchestration layer.
    """

    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def decide_execution_plan(self, schema_result: dict[str, Any]) -> dict[str, bool]:
        modalities = schema_result.get("available_modalities", {})

        plan = {
            "run_profiling": modalities.get("transactions", False),
            "run_transaction": modalities.get("transactions", False),
            "run_graph": modalities.get("transactions", False),
            "run_geo": modalities.get("locations", False),
            "run_communication": modalities.get("sms", False) or modalities.get("mails", False),
            "run_audio": modalities.get("audio", False),  # placeholder for later
            "run_fusion": True,
            "run_output": True,
        }

        return plan

    def run(
        self,
        dataset: dict[str, Any],
        dataset_name: str,
        schema_agent,
        profiling_agent,
        transaction_agent,
        graph_agent,
        geo_agent,
        communication_agent,
        risk_fusion_agent,
        output_agent,
    ) -> dict[str, Any]:
        start = time.time()

        schema_result = schema_agent.run(dataset)
        plan = self.decide_execution_plan(schema_result)

        profiling_result = {"status": "skipped"}
        transaction_result = {"status": "skipped", "scored_transactions": None, "top_candidates": []}
        graph_result = {"status": "skipped", "scored_transactions": None, "top_candidates": [], "graph_summary": {}}
        geo_result = {"status": "skipped", "transaction_geo_scores": None, "top_users": [], "top_transactions": []}
        communication_result = {
            "status": "skipped",
            "transaction_text_scores": None,
            "top_messages": [],
            "top_users": [],
            "top_transactions": [],
        }
        fusion_result = {"status": "skipped", "fused_scores": None, "top_candidates": [], "summary": {}}
        output_result = {"status": "skipped", "validation": {}, "output_file": None, "top_output_candidates": []}

        if plan["run_profiling"]:
            profiling_result = profiling_agent.run(dataset)

        if plan["run_transaction"]:
            transaction_result = transaction_agent.run(dataset, profiling_result)

        if plan["run_graph"]:
            graph_result = graph_agent.run(dataset)

        if plan["run_geo"]:
            geo_result = geo_agent.run(dataset)

        if plan["run_communication"]:
            communication_result = communication_agent.run(dataset)

        if plan["run_fusion"]:
            fusion_result = risk_fusion_agent.run(
                dataset,
                transaction_result,
                graph_result,
                geo_result,
                communication_result,
            )

        if plan["run_output"]:
            output_result = output_agent.run(dataset, fusion_result, dataset_name)

        result = {
            "status": "ok",
            "execution_plan": plan,
            "schema_result": schema_result,
            "profiling_result": profiling_result,
            "transaction_result": transaction_result,
            "graph_result": graph_result,
            "geo_result": geo_result,
            "communication_result": communication_result,
            "fusion_result": fusion_result,
            "output_result": output_result,
        }

        self.resource_manager.record_agent_time("OrchestratorAgent", time.time() - start)
        return result