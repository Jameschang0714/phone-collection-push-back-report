from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from .data_loading import load_coll_kpi_sources, load_group_mapping, load_targets

PAYABLE_TERMS_FILTER = 1
KPI_FLAG = "Y"


@dataclass(frozen=True)
class TargetRate:
    basic: float | None
    short_term: float | None


def _build_target_lookup(target_df: pd.DataFrame) -> Dict[tuple[str, str], TargetRate]:
    lookup: Dict[tuple[str, str], TargetRate] = {}
    for _, row in target_df.iterrows():
        group = str(row["group"]).upper()
        lookup[(group, "MOTOR")] = TargetRate(row.get("moto_basic"), row.get("moto_vip"))
        lookup[(group, "VEHICLE")] = TargetRate(row.get("vehicle_basic"), row.get("vehicle_vip"))
    return lookup


def _parse_group(raw: str) -> tuple[str | None, str | None]:
    if not raw or not isinstance(raw, str):
        return None, None
    tokens = raw.replace("&", " ").replace("/", " ").split()
    product = None
    team = None
    for token in tokens:
        upper = token.upper()
        if upper in {"M1", "M2", "M3"}:
            team = upper
        if upper in {"MOTOR", "VEHICLE", "SME"}:
            product = "VEHICLE" if upper == "SME" else upper
    if product is None and tokens:
        product = tokens[0].upper()
    return product, team


def _prepare_group_mapping(path: Path) -> pd.DataFrame:
    group_df = load_group_mapping(path)
    product_team = group_df["group_raw"].apply(_parse_group)
    group_df["product"] = product_team.apply(lambda x: x[0])
    group_df["team"] = product_team.apply(lambda x: x[1])
    group_df["group_display"] = group_df["group_raw"].str.strip()
    filtered = group_df.drop_duplicates(subset="collector_id", keep="first").copy()
    return filtered


def _calculate_daily_metrics(df: pd.DataFrame) -> pd.DataFrame:
    eligible = df[
        (df["kpi_calculation"] == KPI_FLAG)
        & (df["payable_terms"] == PAYABLE_TERMS_FILTER)
        & df["payable_date"].notna()
    ].copy()

    if eligible.empty:
        return pd.DataFrame()

    eligible["data_date"] = eligible["data_date"].dt.normalize()
    eligible["payable_date"] = eligible["payable_date"].dt.normalize()

    daily = (
        eligible.groupby(["data_date", "collector_id", "payable_date"])
        .agg(
            case_count=("payable_installment", "size"),
            case_amount=("payable_installment", "sum"),
            collected_count=("actual_recovery_amount", lambda s: (s.notna() & (s > 0)).sum()),
            collected_amount=("actual_recovery_amount", "sum"),
        )
        .reset_index()
    )

    pivot_frames = []
    index_cols = ["data_date", "collector_id"]
    for metric in ["case_count", "case_amount", "collected_count", "collected_amount"]:
        pivot = daily.pivot_table(
            index=index_cols,
            columns="payable_date",
            values=metric,
            fill_value=0,
        )
        pivot.columns = [f"{metric}__{col.date()}" for col in pivot.columns]
        pivot_frames.append(pivot)

    summary = pd.concat(pivot_frames, axis=1).reset_index()
    return summary


def _summarise_agent(
    daily: pd.DataFrame,
    groups: pd.DataFrame,
    target_lookup: Dict[tuple[str, str], TargetRate],
) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()

    summary = groups.merge(daily, on="collector_id", how="inner")

    numeric_cols = [
        c
        for c in summary.columns
        if c.startswith("case_")
        or c.startswith("collected_")
        or c.startswith("total_")
        or c.startswith("target_")
        or c.startswith("gap_")
        or c in {"actual_rate", "achv_ratio_short", "achv_ratio_basic"}
    ]

    case_cols = [c for c in summary.columns if c.startswith("case_count__")]
    collected_cols = [c for c in summary.columns if c.startswith("collected_count__")]
    case_amt_cols = [c for c in summary.columns if c.startswith("case_amount__")]
    collected_amt_cols = [c for c in summary.columns if c.startswith("collected_amount__")]

    for col in case_cols + collected_cols + case_amt_cols + collected_amt_cols:
        if col not in summary.columns:
            summary[col] = 0

    summary["total_case_count"] = summary[case_cols].sum(axis=1)
    summary["total_collected_count"] = summary[collected_cols].sum(axis=1)
    summary["total_case_amount"] = summary[case_amt_cols].sum(axis=1)
    summary["total_collected_amount"] = summary[collected_amt_cols].sum(axis=1)

    summary["actual_rate"] = summary.apply(
        lambda row: row["total_collected_count"] / row["total_case_count"]
        if row["total_case_count"]
        else 0,
        axis=1,
    )

    def compute_targets(row: pd.Series) -> pd.Series:
        team_value = row.get('team')
        team = team_value.upper() if isinstance(team_value, str) else ''
        product_value = row.get('product')
        product = product_value.upper() if isinstance(product_value, str) else ''
        rate = target_lookup.get((team, product))
        basic_rate = rate.basic if rate else None
        short_rate = rate.short_term if rate else None
        total_cases = row["total_case_count"]
        total_amount = row["total_case_amount"]
        result = {
            "target_rate_basic": basic_rate,
            "target_rate_short": short_rate,
        }
        if basic_rate is not None:
            result["target_cases_basic"] = total_cases * basic_rate
            result["target_amount_basic"] = total_amount * basic_rate
        else:
            result["target_cases_basic"] = None
            result["target_amount_basic"] = None
        if short_rate is not None:
            result["target_cases_short"] = total_cases * short_rate
            result["target_amount_short"] = total_amount * short_rate
        else:
            result["target_cases_short"] = None
            result["target_amount_short"] = None
        return pd.Series(result)

    summary = pd.concat([summary, summary.apply(compute_targets, axis=1)], axis=1)

    summary["gap_cases_short"] = summary["target_cases_short"] - summary["total_collected_count"]
    summary["gap_cases_basic"] = summary["target_cases_basic"] - summary["total_collected_count"]
    summary["gap_amount_short"] = summary["target_amount_short"] - summary["total_collected_amount"]
    summary["gap_amount_basic"] = summary["target_amount_basic"] - summary["total_collected_amount"]

    summary["achv_ratio_short"] = summary.apply(
        lambda row: row["actual_rate"] / row["target_rate_short"]
        if row["target_rate_short"]
        else None,
        axis=1,
    )
    summary["achv_ratio_basic"] = summary.apply(
        lambda row: row["actual_rate"] / row["target_rate_basic"]
        if row["target_rate_basic"]
        else None,
        axis=1,
    )

    summary = summary.sort_values(["data_date", "team", "product", "group_display", "collector_name"])
    summary = summary.reset_index(drop=True)
    return summary


def _summarise_team(agent_df: pd.DataFrame) -> pd.DataFrame:
    if agent_df.empty:
        return pd.DataFrame()

    filtered = agent_df.dropna(subset=["team", "product"]).copy()
    grouped = (
        filtered.groupby(["data_date", "team", "product"])[
            [
                "total_case_count",
                "total_collected_count",
                "total_case_amount",
                "total_collected_amount",
                "target_cases_short",
                "target_cases_basic",
            ]
        ]
        .sum()
        .reset_index()
    )

    grouped["actual_rate"] = grouped.apply(
        lambda row: row["total_collected_count"] / row["total_case_count"]
        if row["total_case_count"]
        else 0,
        axis=1,
    )
    grouped["gap_cases_short"] = grouped["target_cases_short"] - grouped["total_collected_count"]
    grouped["gap_cases_basic"] = grouped["target_cases_basic"] - grouped["total_collected_count"]
    grouped = grouped.sort_values(["data_date", "team", "product"])
    grouped = grouped.reset_index(drop=True)
    return grouped


def prepare_metrics(
    base_dir: Path,
    coll_filename: str,
    group_filename: str,
    target_filename: str,
    daily_dir: str | None = None,
) -> Dict[str, pd.DataFrame | pd.Timestamp | List[pd.Timestamp]]:
    main_path = base_dir / coll_filename if coll_filename else None
    daily_path = base_dir / daily_dir if daily_dir else None

    coll_df = load_coll_kpi_sources(main_path, daily_path)
    coll_df = coll_df.dropna(subset=["data_date"])

    available_dates = sorted(coll_df["data_date"].dropna().unique())
    payable_dates = sorted(coll_df["payable_date"].dropna().unique())

    group_df = _prepare_group_mapping(base_dir / group_filename)
    valid_collectors = set(group_df['collector_id'].dropna())
    coll_df = coll_df[coll_df['collector_id'].isin(valid_collectors)].copy()

    target_df = load_targets(base_dir / target_filename)
    target_lookup = _build_target_lookup(target_df)

    daily = _calculate_daily_metrics(coll_df)
    agent_summary = _summarise_agent(daily, group_df, target_lookup)
    team_summary = _summarise_team(agent_summary)

    result: Dict[str, pd.DataFrame | pd.Timestamp | List[pd.Timestamp]] = {
        "cutoff_date": max(available_dates) if available_dates else pd.NaT,
        "available_dates": available_dates,
        "payable_dates": payable_dates,
        "agent_summary": agent_summary,
        "team_summary": team_summary,
    }
    return result
