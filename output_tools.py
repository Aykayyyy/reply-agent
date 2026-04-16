from __future__ import annotations

from pathlib import Path
import pandas as pd


def select_final_transactions(
    fused_scores: pd.DataFrame,
    min_count: int = 5,
    max_fraction: float = 0.25,
    risk_threshold: float | None = None,
) -> pd.DataFrame:
    df = fused_scores.copy()

    if df.empty:
        return df

    total_rows = len(df)
    max_count = max(min_count, int(total_rows * max_fraction))

    if risk_threshold is not None:
        selected = df[df["final_risk_score"] >= risk_threshold].copy()
    else:
        # Default strategy: take top candidates by economic score
        selected = df.head(max_count).copy()

    if len(selected) < min_count:
        selected = df.head(min_count).copy()

    if len(selected) >= total_rows:
        selected = df.head(max(1, total_rows - 1)).copy()

    return selected


def validate_output_selection(
    selected: pd.DataFrame,
    all_transactions: pd.DataFrame,
) -> dict:
    total = len(all_transactions)
    selected_count = len(selected)

    return {
        "is_empty": selected_count == 0,
        "is_all": selected_count >= total if total > 0 else False,
        "selected_count": selected_count,
        "total_transactions": total,
        "selected_fraction": (selected_count / total) if total > 0 else 0.0,
    }


def write_output_file(
    selected: pd.DataFrame,
    output_path: str,
) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    transaction_ids = (
        selected["transaction_id"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    with path.open("w", encoding="ascii", errors="ignore") as f:
        for tx_id in transaction_ids:
            f.write(tx_id + "\n")

    return str(path)