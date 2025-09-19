from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

COLL_KPI_EXCEL_MAP: Dict[str, str] = {
    "DATA DATE": "data_date",
    "KPI CALCULATION": "kpi_calculation",
    "COLLECTOR ID": "collector_id",
    "COLLECTOR": "collector_name",
    "PAYABLE DATE": "payable_date",
    "PAYABLE TERMS": "payable_terms",
    "PAYABLE INSTALLMENT": "payable_installment",
    "PUSH BACK TERMS": "push_back_terms",
    "ACTUAL RECOVERY AMOUNT": "actual_recovery_amount",
    "RECOVERY AMOUNT": "recovery_amount",
    "Lookup ID & Date&Y&1": "lookup_key",
}

CSV_COLUMNS_MAP: Dict[str, str] = {
    "DATA_DATE": "data_date",
    "IS_KPI": "kpi_calculation",
    "USR_ID": "collector_id",
    "USR_NME": "collector_name",
    "ASSIGN_AR_DT": "payable_date",
    "AR_TERM": "payable_terms",
    "ASSIGN_TMRENT": "payable_installment",
    "RTN_TERM": "push_back_terms",
    "RCV_AMT_ACTUAL": "actual_recovery_amount",
    "RCV_AMT": "recovery_amount",
    "ASSIGN_TMRENT_ADJ": "payable_installment_adjusted",
    "ASSIGN_AMT": "os_amount",
    "ASSIGN_AMT_ADJ": "os_amount_adjusted",
    "GROUP_ID": "group_id",
    "GROUP_NME": "group_name",
    "USR_POINT": "productivity_point",
    "GROUP_POINT": "group_productivity_point",
    "PROD_TYP_1": "product_type_1",
    "PROD_TYP_2": "product_type_2",
    "PROD_TYP_3": "product_type_3",
    "ASSIGN_TYPE_NME": "assign_type",
    "SRC_FLG": "data_source",
    "PULL_BACK_DT": "pull_back_date",
    "REPOSSESSOR_ID": "repossessor_id",
    "REPOSSESSOR": "repossessor",
}

GROUP_ENGLISH_MAP: Dict[str, str] = {
    "Group": "group_raw",
    "ID": "collector_id",
    "Agent Name": "collector_name",
}

DATE_COLUMNS = ["data_date", "payable_date"]
NUMERIC_COLUMNS = [
    "payable_terms",
    "payable_installment",
    "push_back_terms",
    "actual_recovery_amount",
    "recovery_amount",
]
STRING_COLUMNS = ["kpi_calculation", "collector_id", "collector_name"]


def _match_columns(columns: Iterable[str], mapping: Dict[str, str]) -> Dict[str, str]:
    rename_map: Dict[str, str] = {}
    for col in columns:
        if col is None:
            continue
        english = str(col).split("\n")[-1].strip()
        if english in mapping:
            rename_map[col] = mapping[english]
    expected = set(mapping.values())
    found = set(rename_map.values())
    missing = expected - found
    if missing:
        raise KeyError(f"Columns not found: {sorted(missing)}")
    return rename_map


@lru_cache(maxsize=32)
def _load_coll_kpi_excel(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    df = pd.read_excel(path, sheet_name="COLL_KPI_DTL", header=1)
    rename_map = _match_columns(df.columns, COLL_KPI_EXCEL_MAP)
    df = df[list(rename_map.keys())].rename(columns=rename_map)
    return _standardise_common(df)


@lru_cache(maxsize=128)
def _load_coll_kpi_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    df = pd.read_csv(path, dtype=str, low_memory=False)
    rename_map = {col: dest for col, dest in CSV_COLUMNS_MAP.items() if col in df.columns}
    df = df.rename(columns=rename_map)
    return _standardise_common(df)


def _standardise_common(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure required columns exist
    for col in STRING_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].astype("string").str.strip()
    df["kpi_calculation"] = df["kpi_calculation"].str.upper()

    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df[col] = pd.NaT

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "lookup_key" not in df.columns:
        df["lookup_key"] = pd.Series("", index=df.index, dtype="string")

    return df


def load_coll_kpi(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_coll_kpi_csv(str(path))
    return _load_coll_kpi_excel(str(path))


def load_coll_kpi_sources(main_path: Path | None, daily_dir: Path | None) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    if main_path and main_path.exists():
        frames.append(load_coll_kpi(main_path))

    if daily_dir and daily_dir.exists():
        for file_path in sorted(daily_dir.iterdir()):
            if file_path.suffix.lower() in {".csv", ".xlsx", ".xls"}:
                frames.append(load_coll_kpi(file_path))

    if not frames:
        raise FileNotFoundError("No KPI source files found.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["collector_id"])
    combined["collector_id"] = combined["collector_id"].astype("string").str.strip()
    combined["collector_name"] = combined["collector_name"].astype("string").str.strip()
    combined = combined.sort_values(["data_date", "collector_id", "payable_date"], na_position="last")
    combined = combined.reset_index(drop=True)
    return combined


@lru_cache(maxsize=1)
def load_group_mapping(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, header=0)
    rename_map = _match_columns(df.columns, GROUP_ENGLISH_MAP)
    df = df[list(rename_map.keys())].rename(columns=rename_map)
    df["collector_id"] = df["collector_id"].astype("string").str.strip()
    df["collector_name"] = df["collector_name"].astype("string").str.strip()
    df["group_raw"] = df["group_raw"].astype("string").str.strip()
    return df


@lru_cache(maxsize=1)
def load_targets(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Target ", header=None)
    header_main = raw.iloc[1].ffill()
    header_sub = raw.iloc[2]
    data = raw.iloc[3:].copy()

    mapped_columns: list[str] = []
    for main, sub in zip(header_main, header_sub):
        main_label = str(main).strip().lower()
        sub_label = str(sub).strip().lower() if pd.notna(sub) else ""
        if main_label == "group":
            mapped_columns.append("group")
        elif main_label == "moto":
            mapped_columns.append(f"moto_{sub_label}")
        elif main_label == "vehicle and sme":
            mapped_columns.append(f"vehicle_{sub_label}")
        else:
            mapped_columns.append("")
    data.columns = mapped_columns
    data = data.loc[:, [col for col in data.columns if col]]
    data["group"] = data["group"].astype("string").str.strip().str.upper()
    numeric_cols = [c for c in data.columns if c != "group"]
    data[numeric_cols] = data[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return data.reset_index(drop=True)
