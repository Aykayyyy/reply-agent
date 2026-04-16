from __future__ import annotations

import math
import pandas as pd


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if any(pd.isna(v) for v in [lat1, lon1, lat2, lon2]):
        return 0.0

    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def prepare_locations(locations: pd.DataFrame) -> pd.DataFrame:
    df = locations.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if "lat" in df.columns:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")

    if "lng" in df.columns:
        df["lng"] = pd.to_numeric(df["lng"], errors="coerce")

    return df


def compute_user_geo_features(locations: pd.DataFrame) -> pd.DataFrame:
    df = prepare_locations(locations)

    if df.empty or "user_id" not in df.columns:
        return pd.DataFrame(
            columns=[
                "user_id",
                "max_jump_km",
                "avg_jump_km",
                "max_speed_kmh",
                "location_event_count",
            ]
        )

    df = df.sort_values(["user_id", "timestamp"]).copy()

    rows = []

    for user_id, group in df.groupby("user_id"):
        group = group.sort_values("timestamp").copy()
        distances = []
        speeds = []

        prev_row = None
        for _, row in group.iterrows():
            if prev_row is not None:
                dist = haversine_km(
                    prev_row["lat"], prev_row["lng"],
                    row["lat"], row["lng"]
                )
                distances.append(dist)

                if pd.notna(prev_row["timestamp"]) and pd.notna(row["timestamp"]):
                    hours = (row["timestamp"] - prev_row["timestamp"]).total_seconds() / 3600.0
                    if hours > 0:
                        speeds.append(dist / hours)

            prev_row = row

        rows.append(
            {
                "user_id": user_id,
                "max_jump_km": max(distances) if distances else 0.0,
                "avg_jump_km": sum(distances) / len(distances) if distances else 0.0,
                "max_speed_kmh": max(speeds) if speeds else 0.0,
                "location_event_count": int(len(group)),
            }
        )

    return pd.DataFrame(rows)


def score_geo_risk(locations: pd.DataFrame) -> pd.DataFrame:
    features = compute_user_geo_features(locations)

    if features.empty:
        return pd.DataFrame(
            columns=[
                "user_id",
                "max_jump_km",
                "avg_jump_km",
                "max_speed_kmh",
                "location_event_count",
                "geo_risk_score",
            ]
        )

    scored = features.copy()

    scored["max_jump_km_capped"] = scored["max_jump_km"].clip(0, 5000)
    scored["avg_jump_km_capped"] = scored["avg_jump_km"].clip(0, 2000)
    scored["max_speed_kmh_capped"] = scored["max_speed_kmh"].clip(0, 2000)
    scored["location_event_count_capped"] = scored["location_event_count"].clip(0, 100)

    scored["geo_risk_score"] = (
        0.35 * (scored["max_jump_km_capped"] / 5000.0)
        + 0.45 * (scored["max_speed_kmh_capped"] / 2000.0)
        + 0.10 * (scored["avg_jump_km_capped"] / 2000.0)
        + 0.10 * (1 - (scored["location_event_count_capped"] / 100.0))
    )

    return scored[
        [
            "user_id",
            "max_jump_km",
            "avg_jump_km",
            "max_speed_kmh",
            "location_event_count",
            "geo_risk_score",
        ]
    ].sort_values("geo_risk_score", ascending=False)


def attach_geo_risk_to_transactions(
    transactions: pd.DataFrame,
    geo_scores: pd.DataFrame,
) -> pd.DataFrame:
    tx = transactions.copy()

    if tx.empty:
        return pd.DataFrame()

    if "sender_id" not in tx.columns:
        tx["sender_id"] = pd.NA

    merged = tx.merge(
        geo_scores[["user_id", "geo_risk_score"]],
        left_on="sender_id",
        right_on="user_id",
        how="left",
    )

    merged["geo_risk_score"] = merged["geo_risk_score"].fillna(0.0)

    return merged[
        [
            "transaction_id",
            "sender_id",
            "recipient_id",
            "amount",
            "geo_risk_score",
        ]
    ].sort_values("geo_risk_score", ascending=False)