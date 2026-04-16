from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


SUSPICIOUS_KEYWORDS = [
    "urgent",
    "immediately",
    "asap",
    "transfer now",
    "send now",
    "wire now",
    "account blocked",
    "verify account",
    "verification",
    "otp",
    "password",
    "pin",
    "security code",
    "bank issue",
    "limited time",
    "act now",
    "don't tell",
    "do not tell",
    "secret",
    "confidential",
    "forward this",
    "split the payment",
    "split payment",
    "half now",
    "remaining later",
    "refund",
    "chargeback",
    "gift card",
    "crypto",
    "wallet",
]


def _ensure_dataframe(data: pd.DataFrame | None) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    return data.copy()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _keyword_score(text: str, keywords: Iterable[str]) -> tuple[int, list[str]]:
    clean = _normalize_text(text)
    hits = [kw for kw in keywords if kw in clean]
    return len(hits), hits


def prepare_messages(messages: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_dataframe(messages)

    if df.empty:
        return pd.DataFrame(columns=["sender_id", "recipient_id", "user_id", "text", "timestamp", "subject"])

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "text" not in df.columns:
        df["text"] = ""

    if "subject" not in df.columns:
        df["subject"] = ""

    for col in ["sender_id", "recipient_id", "user_id", "text", "subject"]:
        if col not in df.columns:
            df[col] = pd.NA

    return df


def score_message_dataframe(messages: pd.DataFrame, source_name: str) -> pd.DataFrame:
    df = prepare_messages(messages)

    if df.empty:
        return pd.DataFrame(
            columns=[
                "source",
                "sender_id",
                "recipient_id",
                "user_id",
                "text",
                "subject",
                "timestamp",
                "keyword_hits",
                "keyword_count",
                "text_risk_score",
            ]
        )

    scored_rows = []
    for _, row in df.iterrows():
        text = f"{row.get('subject', '')} {row.get('text', '')}"
        keyword_count, keyword_hits = _keyword_score(text, SUSPICIOUS_KEYWORDS)

        # Simple bounded score
        text_risk_score = min(keyword_count / 5.0, 1.0)

        scored_rows.append(
            {
                "source": source_name,
                "sender_id": row.get("sender_id"),
                "recipient_id": row.get("recipient_id"),
                "user_id": row.get("user_id"),
                "text": row.get("text"),
                "subject": row.get("subject"),
                "timestamp": row.get("timestamp"),
                "keyword_hits": keyword_hits,
                "keyword_count": keyword_count,
                "text_risk_score": text_risk_score,
            }
        )

    return pd.DataFrame(scored_rows).sort_values("text_risk_score", ascending=False)


def combine_sms_and_mails(sms: pd.DataFrame, mails: pd.DataFrame) -> pd.DataFrame:
    sms_scored = score_message_dataframe(sms, "sms")
    mails_scored = score_message_dataframe(mails, "mail")

    combined = pd.concat([sms_scored, mails_scored], ignore_index=True)

    if combined.empty:
        return combined

    return combined.sort_values(["text_risk_score", "keyword_count"], ascending=[False, False])


def score_users_from_messages(messages_scored: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_dataframe(messages_scored)

    if df.empty:
        return pd.DataFrame(columns=["user_id", "message_count", "avg_text_risk_score", "max_text_risk_score"])

    # Create a best-effort actor id
    df["actor_id"] = df["sender_id"].fillna(df["user_id"])

    grouped = (
        df.groupby("actor_id")
        .agg(
            message_count=("text_risk_score", "count"),
            avg_text_risk_score=("text_risk_score", "mean"),
            max_text_risk_score=("text_risk_score", "max"),
        )
        .reset_index()
        .rename(columns={"actor_id": "user_id"})
    )

    return grouped.sort_values("max_text_risk_score", ascending=False)


def attach_text_risk_to_transactions(
    transactions: pd.DataFrame,
    user_message_scores: pd.DataFrame,
) -> pd.DataFrame:
    tx = transactions.copy()

    if tx.empty:
        return pd.DataFrame(
            columns=["transaction_id", "sender_id", "recipient_id", "amount", "text_risk_score"]
        )

    if user_message_scores.empty:
        tx["text_risk_score"] = 0.0
        return tx[["transaction_id", "sender_id", "recipient_id", "amount", "text_risk_score"]]

    merged = tx.merge(
        user_message_scores[["user_id", "max_text_risk_score"]],
        left_on="sender_id",
        right_on="user_id",
        how="left",
    )

    merged["text_risk_score"] = merged["max_text_risk_score"].fillna(0.0)

    return merged[
        ["transaction_id", "sender_id", "recipient_id", "amount", "text_risk_score"]
    ].sort_values("text_risk_score", ascending=False)