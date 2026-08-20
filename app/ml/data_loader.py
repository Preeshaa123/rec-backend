from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "bronze"


def load_bronze_data() -> Dict[str, pd.DataFrame]:
    """Load every bronze CSV into a dictionary keyed by filename stem."""
    data: Dict[str, pd.DataFrame] = {}
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        key = csv_path.stem
        data[key] = pd.read_csv(csv_path)
    return data


def build_treatment_frame(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create HCP-level treatment assignment based on verified attendance at completed events."""
    events = data["events"].copy()
    attendance = data["event_attendance"].copy()

    events["date"] = pd.to_datetime(events["date"])
    attendance["event_id"] = attendance["event_id"].astype(str)

    completed_events = events.loc[
        events["status"].eq("Completed"), ["event_id", "date"]
    ].rename(columns={"date": "treatment_date"})

    treated = attendance.merge(completed_events, on="event_id", how="inner")
    treated = treated.loc[treated["verified_attended"].eq(1), ["hcp_id", "treatment_date"]]
    treated = treated.drop_duplicates(subset=["hcp_id"]).copy()
    treated["treatment_date"] = pd.to_datetime(treated["treatment_date"])
    return treated.reset_index(drop=True)


def build_hcp_outcome_frame(
    data: Dict[str, pd.DataFrame],
    treatment_frame: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build one-row-per-HCP analysis frame with baseline trends and treatment/outcome variables."""
    hcp = data["hcp_master"].copy()
    rx = data["hcp_rx_monthly"].copy()
    marketing = data["marketing_activity"].copy()

    rx["month_dt"] = pd.to_datetime(rx["month"].astype(str) + "-01")
    marketing["date"] = pd.to_datetime(marketing["date"])
    marketing["month_start"] = marketing["date"].dt.to_period("M").dt.to_timestamp()

    if reference_date is None:
        reference_date = treatment_frame["treatment_date"].median()

    window_start = reference_date - pd.DateOffset(months=6)
    window_end = reference_date - pd.DateOffset(days=1)
    post_start = reference_date
    post_end = reference_date + pd.DateOffset(months=3) - pd.DateOffset(days=1)

    pre_rx = rx.loc[
        rx["month_dt"].between(window_start, window_end), ["hcp_id", "month_dt", "nrx", "trx", "competitor_trx"]
    ]
    post_rx = rx.loc[
        rx["month_dt"].between(post_start, post_end), ["hcp_id", "month_dt", "nrx", "trx", "competitor_trx"]
    ]

    pre_agg = (
        pre_rx.groupby("hcp_id")
        .agg(
            avg_nrx_pre=("nrx", "mean"),
            avg_trx_pre=("trx", "mean"),
            avg_competitor_trx_pre=("competitor_trx", "mean"),
            total_nrx_pre=("nrx", "sum"),
            total_trx_pre=("trx", "sum"),
            nrx_trend_pre=("nrx", lambda s: s.iloc[-1] - s.iloc[0] if len(s) > 1 else 0.0),
        )
        .reset_index()
    )

    post_agg = (
        post_rx.groupby("hcp_id")
        .agg(
            avg_nrx_post=("nrx", "mean"),
            avg_trx_post=("trx", "mean"),
            total_nrx_post=("nrx", "sum"),
            total_trx_post=("trx", "sum"),
        )
        .reset_index()
    )

    marketing_agg = (
        marketing.groupby("hcp_id")
        .agg(
            avg_rep_calls=("rep_calls", "mean"),
            avg_emails=("emails", "mean"),
            avg_samples=("samples", "mean"),
            avg_other_events=("other_events", "mean"),
            total_rep_calls=("rep_calls", "sum"),
            total_emails=("emails", "sum"),
            total_samples=("samples", "sum"),
            total_other_events=("other_events", "sum"),
        )
        .reset_index()
    )

    hcp_frame = hcp.merge(pre_agg, on="hcp_id", how="left")
    hcp_frame = hcp_frame.merge(post_agg, on="hcp_id", how="left")
    hcp_frame = hcp_frame.merge(marketing_agg, on="hcp_id", how="left")

    hcp_frame["treatment_date"] = hcp_frame["hcp_id"].map(
        treatment_frame.set_index("hcp_id")["treatment_date"].to_dict()
    )
    hcp_frame["treatment_date"] = hcp_frame["treatment_date"].fillna(reference_date)
    hcp_frame["treatment"] = hcp_frame["hcp_id"].isin(treatment_frame["hcp_id"]).astype(int)
    hcp_frame["outcome_delta_nrx"] = (
        hcp_frame["avg_nrx_post"].fillna(0.0) - hcp_frame["avg_nrx_pre"].fillna(0.0)
    )
    hcp_frame["outcome_delta_trx"] = (
        hcp_frame["avg_trx_post"].fillna(0.0) - hcp_frame["avg_trx_pre"].fillna(0.0)
    )

    # fill missing pre/post aggregates with a safe zero only for the baseline model
    for col in [
        "avg_nrx_pre",
        "avg_trx_pre",
        "avg_competitor_trx_pre",
        "total_nrx_pre",
        "total_trx_pre",
        "avg_nrx_post",
        "avg_trx_post",
        "total_nrx_post",
        "total_trx_post",
        "avg_rep_calls",
        "avg_emails",
        "avg_samples",
        "avg_other_events",
        "total_rep_calls",
        "total_emails",
        "total_samples",
        "total_other_events",
    ]:
        hcp_frame[col] = hcp_frame[col].fillna(0.0)

    return hcp_frame


def dataset_summary(data: Dict[str, pd.DataFrame]) -> dict:
    """Return a compact summary of the bronze dataset layout."""
    summary = {}
    for name, frame in sorted(data.items()):
        summary[name] = {
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "missing": {k: int(v) for k, v in frame.isna().sum().items() if v > 0},
        }
    return summary
