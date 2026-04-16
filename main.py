from pathlib import Path
from pprint import pprint

from agents.schema_agent import SchemaAgent
from agents.profiling_agent import ProfilingAgent
from agents.transaction_agent import TransactionAgent
from agents.graph_agent import GraphAgent
from agents.geo_agent import GeoAgent
from agents.communication_agent import CommunicationAgent
from agents.risk_fusion_agent import RiskFusionAgent
from agents.output_agent import OutputAgent
from agents.orchestrator_agent import OrchestratorAgent
from agents.reasoning_agent import ReasoningAgent

from tools.data_tools import discover_dataset_folders, load_dataset
from utils.config import settings
from utils.resource_manager import ResourceManager


def main() -> None:
    issues = settings.validate()
    if issues:
        print("Configuration issues found:")
        for issue in issues:
            print(f"- {issue}")
        return

    dataset_folders = discover_dataset_folders(settings.data_dir)
    if not dataset_folders:
        print(f"No dataset folders found inside: {settings.data_dir}")
        return

    print("Discovered datasets:")
    for idx, folder in enumerate(dataset_folders, start=1):
        print(f"{idx}. {folder}")

    # Change this index when you want to test another dataset:
    selected_index = 0
    selected_dataset = dataset_folders[selected_index]

    dataset_name = Path(selected_dataset).name
    print(f"\nLoading dataset for testing: {selected_dataset}")

    resource_manager = ResourceManager()
    dataset = load_dataset(selected_dataset)

    schema_agent = SchemaAgent(resource_manager)
    profiling_agent = ProfilingAgent(resource_manager)
    transaction_agent = TransactionAgent(resource_manager)
    graph_agent = GraphAgent(resource_manager)
    geo_agent = GeoAgent(resource_manager)
    communication_agent = CommunicationAgent(resource_manager)
    risk_fusion_agent = RiskFusionAgent(resource_manager)
    output_agent = OutputAgent(resource_manager)
    orchestrator_agent = OrchestratorAgent(resource_manager)
    reasoning_agent = ReasoningAgent(resource_manager)

    orchestration_result = orchestrator_agent.run(
        dataset=dataset,
        dataset_name=dataset_name,
        schema_agent=schema_agent,
        profiling_agent=profiling_agent,
        transaction_agent=transaction_agent,
        graph_agent=graph_agent,
        geo_agent=geo_agent,
        communication_agent=communication_agent,
        risk_fusion_agent=risk_fusion_agent,
        output_agent=output_agent,
    )

    schema_result = orchestration_result["schema_result"]
    profiling_result = orchestration_result["profiling_result"]
    transaction_result = orchestration_result["transaction_result"]
    graph_result = orchestration_result["graph_result"]
    geo_result = orchestration_result["geo_result"]
    communication_result = orchestration_result["communication_result"]
    fusion_result = orchestration_result["fusion_result"]
    output_result = orchestration_result["output_result"]

    reasoning_result = {"status": "skipped", "analysis": "Reasoning skipped."}
    if fusion_result.get("status") != "skipped" and fusion_result.get("top_candidates"):
        reasoning_result = reasoning_agent.run(fusion_result)

    print("\n=== EXECUTION PLAN ===")
    pprint(orchestration_result["execution_plan"])

    print("\n=== SCHEMA SUMMARY ===")
    pprint(schema_result)

    print("\n=== PROFILE SUMMARY ===")
    if profiling_result.get("status") != "skipped":
        pprint(profiling_result["profile_summary"])

    print("\n=== TOP TRANSACTION CANDIDATES ===")
    if transaction_result.get("status") != "skipped":
        for row in transaction_result["top_candidates"][:10]:
            pprint(row)

    print("\n=== GRAPH SUMMARY ===")
    if graph_result.get("status") != "skipped":
        pprint(graph_result["graph_summary"])

    print("\n=== TOP GRAPH CANDIDATES ===")
    if graph_result.get("status") != "skipped":
        for row in graph_result["top_candidates"][:10]:
            pprint(row)

    print("\n=== TOP GEO USERS ===")
    if geo_result.get("status") != "skipped":
        for row in geo_result["top_users"][:10]:
            pprint(row)

    print("\n=== TOP GEO TRANSACTIONS ===")
    if geo_result.get("status") != "skipped":
        for row in geo_result["top_transactions"][:10]:
            pprint(row)

    print("\n=== TOP COMMUNICATION MESSAGES ===")
    if communication_result.get("status") != "skipped":
        for row in communication_result["top_messages"][:10]:
            pprint(row)

    print("\n=== TOP COMMUNICATION USERS ===")
    if communication_result.get("status") != "skipped":
        for row in communication_result["top_users"][:10]:
            pprint(row)

    print("\n=== TOP COMMUNICATION TRANSACTIONS ===")
    if communication_result.get("status") != "skipped":
        for row in communication_result["top_transactions"][:10]:
            pprint(row)

    print("\n=== FUSION SUMMARY ===")
    if fusion_result.get("status") != "skipped":
        pprint(fusion_result["summary"])

    print("\n=== TOP FUSED CANDIDATES ===")
    if fusion_result.get("status") != "skipped":
        for row in fusion_result["top_candidates"][:15]:
            pprint(row)

    print("\n=== OUTPUT VALIDATION ===")
    if output_result.get("status") != "skipped":
        pprint(output_result["validation"])

    print("\n=== OUTPUT FILE ===")
    if output_result.get("status") != "skipped":
        pprint(output_result["output_file"])

    print("\n=== TOP OUTPUT CANDIDATES ===")
    if output_result.get("status") != "skipped":
        for row in output_result["top_output_candidates"][:15]:
            pprint(row)

    print("\n=== LLM FRAUD ANALYSIS ===")
    print(reasoning_result["analysis"])

    print("\n=== RESOURCE SUMMARY ===")
    pprint(resource_manager.summary())


if __name__ == "__main__":
    main()