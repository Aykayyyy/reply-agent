from __future__ import annotations

import pandas as pd
import numpy as np


def prepare_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    df = transactions.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    if "balance_after" in df.columns:
        df["balance_after"] = pd.to_numeric(df["balance_after"], errors="coerce")

    return df


def build_sender_profiles(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_transactions(transactions)

    grouped = df.groupby("sender_id").agg(
        sender_tx_count=("transaction_id", "count"),
        sender_avg_amount=("amount", "mean"),
        sender_std_amount=("amount", "std"),
        sender_median_amount=("amount", "median"),
        sender_max_amount=("amount", "max"),
        sender_min_amount=("amount", "min"),
        sender_unique_recipients=("recipient_id", pd.Series.nunique),
        sender_unique_payment_methods=("payment_method", pd.Series.nunique),
        sender_unique_transaction_types=("transaction_type", pd.Series.nunique),
    ).reset_index()

    grouped["sender_std_amount"] = grouped["sender_std_amount"].fillna(0.0)
    return grouped


def add_sender_profile_features(transactions: pd.DataFrame, sender_profiles: pd.DataFrame) -> pd.DataFrame:
    df = prepare_transactions(transactions)
    merged = df.merge(sender_profiles, on="sender_id", how="left")

    merged["amount_vs_sender_avg"] = np.where(
        merged["sender_avg_amount"].fillna(0) > 0,
        merged["amount"] / merged["sender_avg_amount"],
        0.0,
    )

    merged["amount_minus_sender_avg"] = merged["amount"] - merged["sender_avg_amount"].fillna(0)

    merged["amount_zscore_sender"] = np.where(
        merged["sender_std_amount"].fillna(0) > 0,
        (merged["amount"] - merged["sender_avg_amount"]) / merged["sender_std_amount"],
        0.0,
    )

    return merged


def compute_recipient_novelty(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_transactions(transactions).sort_values(["sender_id", "timestamp"]).copy()

    seen_pairs: dict[tuple[str, str], int] = {}
    novelty_flags: list[int] = []

    for _, row in df.iterrows():
        key = (str(row["sender_id"]), str(row["recipient_id"]))
        novelty_flags.append(0 if key in seen_pairs else 1)
        seen_pairs[key] = seen_pairs.get(key, 0) + 1

    df["new_recipient_flag"] = novelty_flags
    return df[["transaction_id", "new_recipient_flag"]]


def compute_sender_velocity(transactions: pd.DataFrame, window: str = "1H") -> pd.DataFrame:
    df = prepare_transactions(transactions).copy()

    if "timestamp" not in df.columns or df["timestamp"].isna().all():
        return pd.DataFrame({
            "transaction_id": df["transaction_id"],
            "sender_velocity_count": 1
        })

    df = df.sort_values(["sender_id", "timestamp"]).copy()
    velocity_counts: list[int] = []

    for sender_id, group in df.groupby("sender_id"):
        group = group.sort_values("timestamp").copy()
        times = group["timestamp"]
        counts = []

        for ts in times:
            if pd.isna(ts):
                counts.append(1)
                continue
            lower = ts - pd.Timedelta(window)
            count = ((times >= lower) & (times <= ts)).sum()
            counts.append(int(count))

        velocity_counts.extend(counts)

    df["sender_velocity_count"] = velocity_counts
    return df[["transaction_id", "sender_velocity_count"]]


def compute_high_amount_flag(transactions: pd.DataFrame, quantile: float = 0.9) -> pd.DataFrame:
    df = prepare_transactions(transactions).copy()
    threshold = df["amount"].quantile(quantile) if len(df) > 0 else 0.0
    df["high_amount_flag"] = (df["amount"] >= threshold).astype(int)
    return df[["transaction_id", "high_amount_flag"]]


def compute_balance_drop_proxy(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_transactions(transactions).copy()

    # Proxy: lower balance_after relative to amount can be interesting.
    df["balance_drop_proxy"] = np.where(
        df["amount"] > 0,
        (df["amount"] / (df["balance_after"].fillna(0) + 1)),
        0.0,
    )

    return df[["transaction_id", "balance_drop_proxy"]]


def build_transaction_features(transactions: pd.DataFrame) -> pd.DataFrame:
    df = prepare_transactions(transactions)
    sender_profiles = build_sender_profiles(df)
    enriched = add_sender_profile_features(df, sender_profiles)

    recipient_novelty = compute_recipient_novelty(df)
    velocity = compute_sender_velocity(df)
    high_amount = compute_high_amount_flag(df)
    balance_proxy = compute_balance_drop_proxy(df)

    enriched = enriched.merge(recipient_novelty, on="transaction_id", how="left")
    enriched = enriched.merge(velocity, on="transaction_id", how="left")
    enriched = enriched.merge(high_amount, on="transaction_id", how="left")
    enriched = enriched.merge(balance_proxy, on="transaction_id", how="left")

    enriched["new_recipient_flag"] = enriched["new_recipient_flag"].fillna(0)
    enriched["sender_velocity_count"] = enriched["sender_velocity_count"].fillna(1)
    enriched["high_amount_flag"] = enriched["high_amount_flag"].fillna(0)
    enriched["balance_drop_proxy"] = enriched["balance_drop_proxy"].fillna(0.0)

    return enriched


def compute_transaction_risk_scores(feature_df: pd.DataFrame) -> pd.DataFrame:
    df = feature_df.copy()

    # Normalize key signals
    df["amount_vs_sender_avg_capped"] = df["amount_vs_sender_avg"].clip(lower=0, upper=10)
    df["amount_zscore_sender_capped"] = df["amount_zscore_sender"].clip(lower=0, upper=10)
    df["sender_velocity_capped"] = df["sender_velocity_count"].clip(lower=0, upper=10)
    df["balance_drop_proxy_capped"] = df["balance_drop_proxy"].clip(lower=0, upper=10)

    # Simple weighted risk score
    df["transaction_risk_score"] = (
        0.30 * (df["amount_vs_sender_avg_capped"] / 10.0)
        + 0.20 * (df["amount_zscore_sender_capped"] / 10.0)
        + 0.15 * df["new_recipient_flag"]
        + 0.15 * df["high_amount_flag"]
        + 0.10 * (df["sender_velocity_capped"] / 10.0)
        + 0.10 * (df["balance_drop_proxy_capped"] / 10.0)
    )

    df["economic_risk_score"] = df["transaction_risk_score"] * df["amount"].fillna(0)

    return df[
        [
            "transaction_id",
            "sender_id",
            "recipient_id",
            "amount",
            "transaction_risk_score",
            "economic_risk_score",
            "amount_vs_sender_avg",
            "amount_zscore_sender",
            "new_recipient_flag",
            "high_amount_flag",
            "sender_velocity_count",
            "balance_drop_proxy",
        ]
    ].sort_values("economic_risk_score", ascending=False)