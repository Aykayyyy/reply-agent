from __future__ import annotations

import pandas as pd
import networkx as nx


def prepare_graph_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    df = transactions.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    return df


def build_transaction_graph(transactions: pd.DataFrame) -> nx.DiGraph:
    df = prepare_graph_transactions(transactions)

    graph = nx.DiGraph()

    for _, row in df.iterrows():
        sender = str(row["sender_id"])
        recipient = str(row["recipient_id"])
        amount = float(row.get("amount", 0.0))

        if graph.has_edge(sender, recipient):
            graph[sender][recipient]["count"] += 1
            graph[sender][recipient]["total_amount"] += amount
        else:
            graph.add_edge(sender, recipient, count=1, total_amount=amount)

    return graph


def compute_node_metrics(graph: nx.DiGraph) -> pd.DataFrame:
    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())
    in_degree_centrality = nx.in_degree_centrality(graph) if len(graph) > 1 else {}
    out_degree_centrality = nx.out_degree_centrality(graph) if len(graph) > 1 else {}

    rows = []
    for node in graph.nodes():
        rows.append(
            {
                "node_id": node,
                "in_degree": in_degree.get(node, 0),
                "out_degree": out_degree.get(node, 0),
                "in_degree_centrality": in_degree_centrality.get(node, 0.0),
                "out_degree_centrality": out_degree_centrality.get(node, 0.0),
            }
        )

    return pd.DataFrame(rows)


def compute_edge_metrics(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_graph_transactions(transactions)

    edge_stats = (
        df.groupby(["sender_id", "recipient_id"])
        .agg(
            edge_tx_count=("transaction_id", "count"),
            edge_total_amount=("amount", "sum"),
            edge_avg_amount=("amount", "mean"),
        )
        .reset_index()
    )

    return edge_stats


def score_graph_risk(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_graph_transactions(transactions)
    graph = build_transaction_graph(df)
    node_metrics = compute_node_metrics(graph)
    edge_metrics = compute_edge_metrics(df)

    scored = df.merge(
        node_metrics.add_prefix("sender_"),
        left_on="sender_id",
        right_on="sender_node_id",
        how="left",
    )

    scored = scored.merge(
        node_metrics.add_prefix("recipient_"),
        left_on="recipient_id",
        right_on="recipient_node_id",
        how="left",
    )

    scored = scored.merge(
        edge_metrics,
        on=["sender_id", "recipient_id"],
        how="left",
    )

    # Fill missing
    fill_cols = [
        "sender_in_degree",
        "sender_out_degree",
        "sender_in_degree_centrality",
        "sender_out_degree_centrality",
        "recipient_in_degree",
        "recipient_out_degree",
        "recipient_in_degree_centrality",
        "recipient_out_degree_centrality",
        "edge_tx_count",
        "edge_total_amount",
        "edge_avg_amount",
    ]
    for col in fill_cols:
        if col in scored.columns:
            scored[col] = scored[col].fillna(0)

    # Simple graph-based suspicion logic:
    # - sender with many outgoing links can be suspicious
    # - recipient with many incoming links can be suspicious
    # - repeated corridor can be suspicious
    # - large edge total amount can be suspicious
    scored["sender_out_degree_capped"] = scored["sender_out_degree"].clip(0, 10)
    scored["recipient_in_degree_capped"] = scored["recipient_in_degree"].clip(0, 10)
    scored["edge_tx_count_capped"] = scored["edge_tx_count"].clip(0, 10)

    max_edge_total = scored["edge_total_amount"].max() if len(scored) > 0 else 1.0
    if max_edge_total == 0:
        max_edge_total = 1.0

    scored["edge_total_amount_norm"] = scored["edge_total_amount"] / max_edge_total

    scored["graph_risk_score"] = (
        0.30 * (scored["sender_out_degree_capped"] / 10.0)
        + 0.30 * (scored["recipient_in_degree_capped"] / 10.0)
        + 0.20 * (scored["edge_tx_count_capped"] / 10.0)
        + 0.20 * scored["edge_total_amount_norm"]
    )

    return scored[
        [
            "transaction_id",
            "sender_id",
            "recipient_id",
            "graph_risk_score",
            "sender_out_degree",
            "recipient_in_degree",
            "edge_tx_count",
            "edge_total_amount",
        ]
    ].sort_values("graph_risk_score", ascending=False)


def summarize_graph(graph: nx.DiGraph) -> dict:
    return {
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
    }