from __future__ import annotations

from typing import Any
import pandas as pd


TRANSACTION_COLUMN_CANDIDATES = {
    "transaction_id": ["transaction_id", "tx_id", "id", "transaction", "transactionid"],
    "sender_id": ["sender_id", "sender", "from_user", "source", "payer", "from"],
    "recipient_id": ["recipient_id", "recipient", "to_user", "target", "payee", "to"],
    "transaction_type": ["transaction_type", "type", "payment_type", "transaction_kind"],
    "amount": ["amount", "value", "transaction_amount", "sum", "price"],
    "location": ["location", "city", "merchant_location", "place"],
    "payment_method": ["payment_method", "method", "payment_channel", "channel"],
    "sender_iban": ["sender_iban", "from_iban", "source_iban"],
    "recipient_iban": ["recipient_iban", "to_iban", "target_iban"],
    "balance_after": ["balance_after", "balance", "remaining_balance", "post_balance"],
    "description": ["description", "memo", "note", "details", "message"],
    "timestamp": ["timestamp", "time", "datetime", "date", "created_at"],
}

LOCATION_COLUMN_CANDIDATES = {
    "user_id": ["user_id", "bio_tag", "biotag", "sender_id", "citizen_id", "id"],
    "timestamp": ["timestamp", "datetime", "time", "date", "created_at"],
    "lat": ["lat", "latitude"],
    "lng": ["lng", "lon", "long", "longitude"],
}

MESSAGE_COLUMN_CANDIDATES = {
    "sender_id": ["sender_id", "sender", "from_user", "from"],
    "recipient_id": ["recipient_id", "recipient", "to_user", "to"],
    "user_id": ["user_id", "userid", "id"],
    "text": ["text", "message", "body", "content", "sms", "mail"],
    "timestamp": ["timestamp", "datetime", "time", "date", "created_at"],
    "subject": ["subject", "title"],
}

USER_COLUMN_CANDIDATES = {
    "user_id": ["user_id", "userid", "id", "bio_tag", "biotag", "citizen_id"],
}


def _normalize_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def find_best_column_mapping(
    columns: list[str],
    candidates: dict[str, list[str]],
) -> dict[str, str]:
    normalized_to_original = {_normalize_name(col): col for col in columns}
    mapping: dict[str, str] = {}

    for standard_name, aliases in candidates.items():
        for alias in aliases:
            norm_alias = _normalize_name(alias)
            if norm_alias in normalized_to_original:
                mapping[standard_name] = normalized_to_original[norm_alias]
                break

    return mapping


def rename_columns_to_standard(
    df: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    reverse_mapping = {raw_name: standard_name for standard_name, raw_name in mapping.items()}
    renamed = df.rename(columns=reverse_mapping).copy()
    return renamed


def ensure_required_columns(
    df: pd.DataFrame,
    required_columns: list[str],
) -> pd.DataFrame:
    out = df.copy()
    for col in required_columns:
        if col not in out.columns:
            out[col] = pd.NA
    return out


def normalize_transactions_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    mapping = find_best_column_mapping(list(df.columns), TRANSACTION_COLUMN_CANDIDATES)
    normalized = rename_columns_to_standard(df, mapping)

    required = [
        "transaction_id",
        "sender_id",
        "recipient_id",
        "transaction_type",
        "amount",
        "location",
        "payment_method",
        "sender_iban",
        "recipient_iban",
        "balance_after",
        "description",
        "timestamp",
    ]
    normalized = ensure_required_columns(normalized, required)

    if "timestamp" in normalized.columns:
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], errors="coerce")

    if "amount" in normalized.columns:
        normalized["amount"] = pd.to_numeric(normalized["amount"], errors="coerce").fillna(0.0)

    if "balance_after" in normalized.columns:
        normalized["balance_after"] = pd.to_numeric(
            normalized["balance_after"], errors="coerce"
        )

    metadata = {
        "mapping": mapping,
        "missing_standard_columns": [col for col in required if col not in mapping],
        "columns_after_normalization": list(normalized.columns),
    }
    return normalized, metadata


def _to_dataframe(data: Any) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()

    if isinstance(data, pd.DataFrame):
        return data.copy()

    if isinstance(data, list):
        if len(data) == 0:
            return pd.DataFrame()
        if isinstance(data[0], dict):
            return pd.DataFrame(data)
        return pd.DataFrame({"value": data})

    if isinstance(data, dict):
        # handle dict of records or dict-like object
        try:
            return pd.DataFrame(data)
        except Exception:
            return pd.DataFrame([data])

    return pd.DataFrame({"value": [data]})


def normalize_locations_df(data: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = _to_dataframe(data)
    mapping = find_best_column_mapping(list(df.columns), LOCATION_COLUMN_CANDIDATES)
    normalized = rename_columns_to_standard(df, mapping)
    required = ["user_id", "timestamp", "lat", "lng"]
    normalized = ensure_required_columns(normalized, required)

    if "timestamp" in normalized.columns:
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], errors="coerce")

    if "lat" in normalized.columns:
        normalized["lat"] = pd.to_numeric(normalized["lat"], errors="coerce")

    if "lng" in normalized.columns:
        normalized["lng"] = pd.to_numeric(normalized["lng"], errors="coerce")

    metadata = {
        "mapping": mapping,
        "missing_standard_columns": [col for col in required if col not in mapping],
        "columns_after_normalization": list(normalized.columns),
    }
    return normalized, metadata


def normalize_messages_df(data: Any, default_text_field: str = "text") -> tuple[pd.DataFrame, dict[str, Any]]:
    df = _to_dataframe(data)
    mapping = find_best_column_mapping(list(df.columns), MESSAGE_COLUMN_CANDIDATES)
    normalized = rename_columns_to_standard(df, mapping)

    if default_text_field not in normalized.columns:
        # create a best-effort text field from available likely columns
        for fallback in ["sms", "mail", "message", "body", "content"]:
            if fallback in normalized.columns:
                normalized[default_text_field] = normalized[fallback]
                break

    required = ["sender_id", "recipient_id", "user_id", "text", "timestamp", "subject"]
    normalized = ensure_required_columns(normalized, required)

    if "timestamp" in normalized.columns:
        normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], errors="coerce")

    metadata = {
        "mapping": mapping,
        "missing_standard_columns": [col for col in required if col not in mapping],
        "columns_after_normalization": list(normalized.columns),
    }
    return normalized, metadata


def normalize_users_df(data: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = _to_dataframe(data)
    mapping = find_best_column_mapping(list(df.columns), USER_COLUMN_CANDIDATES)
    normalized = rename_columns_to_standard(df, mapping)

    required = ["user_id"]
    normalized = ensure_required_columns(normalized, required)

    metadata = {
        "mapping": mapping,
        "missing_standard_columns": [col for col in required if col not in mapping],
        "columns_after_normalization": list(normalized.columns),
    }
    return normalized, metadata