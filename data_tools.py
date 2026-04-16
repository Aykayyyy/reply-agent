import json
from pathlib import Path
from typing import Any

import pandas as pd

from tools.schema_tools import (
    normalize_locations_df,
    normalize_messages_df,
    normalize_transactions_df,
    normalize_users_df,
)


EXPECTED_FILES = {
    "transactions": "transactions.csv",
    "users": "users.json",
    "locations": "locations.json",
    "sms": "sms.json",
    "mails": "mails.json",
    "audio_dir": "audio",
}


def _safe_load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_transactions_raw(dataset_path: str) -> pd.DataFrame:
    path = Path(dataset_path) / EXPECTED_FILES["transactions"]
    if not path.exists():
        raise FileNotFoundError(f"Missing transactions file: {path}")
    return pd.read_csv(path)


def load_json_if_exists(dataset_path: str, filename: str) -> Any | None:
    path = Path(dataset_path) / filename
    if not path.exists():
        return None
    return _safe_load_json(path)


def list_audio_files(dataset_path: str) -> list[str]:
    audio_path = Path(dataset_path) / EXPECTED_FILES["audio_dir"]
    if not audio_path.exists() or not audio_path.is_dir():
        return []

    return sorted(
        [
            str(p)
            for p in audio_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg"}
        ]
    )


def dataset_file_presence(dataset_path: str) -> dict[str, bool]:
    base = Path(dataset_path)
    return {
        "transactions": (base / EXPECTED_FILES["transactions"]).exists(),
        "users": (base / EXPECTED_FILES["users"]).exists(),
        "locations": (base / EXPECTED_FILES["locations"]).exists(),
        "sms": (base / EXPECTED_FILES["sms"]).exists(),
        "mails": (base / EXPECTED_FILES["mails"]).exists(),
        "audio": (base / EXPECTED_FILES["audio_dir"]).exists(),
    }


def load_dataset(dataset_path: str) -> dict[str, Any]:
    dataset_path = str(dataset_path)

    transactions_raw = load_transactions_raw(dataset_path)
    users_raw = load_json_if_exists(dataset_path, EXPECTED_FILES["users"])
    locations_raw = load_json_if_exists(dataset_path, EXPECTED_FILES["locations"])
    sms_raw = load_json_if_exists(dataset_path, EXPECTED_FILES["sms"])
    mails_raw = load_json_if_exists(dataset_path, EXPECTED_FILES["mails"])
    audio_files = list_audio_files(dataset_path)

    transactions, transactions_meta = normalize_transactions_df(transactions_raw)
    users, users_meta = normalize_users_df(users_raw)
    locations, locations_meta = normalize_locations_df(locations_raw)
    sms, sms_meta = normalize_messages_df(sms_raw)
    mails, mails_meta = normalize_messages_df(mails_raw)

    return {
        "dataset_path": dataset_path,
        "presence": dataset_file_presence(dataset_path),

        # raw
        "transactions_raw": transactions_raw,
        "users_raw": users_raw,
        "locations_raw": locations_raw,
        "sms_raw": sms_raw,
        "mails_raw": mails_raw,

        # normalized
        "transactions": transactions,
        "users": users,
        "locations": locations,
        "sms": sms,
        "mails": mails,
        "audio_files": audio_files,

        # schema metadata
        "schema_metadata": {
            "transactions": transactions_meta,
            "users": users_meta,
            "locations": locations_meta,
            "sms": sms_meta,
            "mails": mails_meta,
        },
    }


def summarize_dataframe(df: Any) -> dict[str, Any]:
    if df is None:
        return {"count": 0, "type": "missing", "sample_columns": []}

    if isinstance(df, pd.DataFrame):
        return {
            "count": int(len(df)),
            "type": "dataframe",
            "sample_columns": list(df.columns),
        }

    return {"count": 1, "type": type(df).__name__, "sample_columns": []}


def summarize_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    transactions: pd.DataFrame = dataset["transactions"]
    users: pd.DataFrame = dataset["users"]
    locations: pd.DataFrame = dataset["locations"]
    sms: pd.DataFrame = dataset["sms"]
    mails: pd.DataFrame = dataset["mails"]

    return {
        "dataset_path": dataset["dataset_path"],
        "presence": dataset["presence"],
        "transactions_rows": int(len(transactions)),
        "transactions_columns": list(transactions.columns),
        "users_summary": summarize_dataframe(users),
        "locations_summary": summarize_dataframe(locations),
        "sms_summary": summarize_dataframe(sms),
        "mails_summary": summarize_dataframe(mails),
        "audio_files_count": len(dataset["audio_files"]),
        "schema_metadata": dataset["schema_metadata"],
    }


def discover_dataset_folders(data_dir: str) -> list[str]:
    base = Path(data_dir)
    if not base.exists():
        return []

    dataset_dirs = [str(p) for p in base.iterdir() if p.is_dir()]
    return sorted(dataset_dirs)