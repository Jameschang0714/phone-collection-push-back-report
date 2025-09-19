import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ==============================
# Constants & Helpers
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_AGENT_SUMMARY = BASE_DIR / "agent_summary.parquet"
DEFAULT_TEAM_SUMMARY = BASE_DIR / "team_summary.parquet"
DEFAULT_AGENT_BUCKET = BASE_DIR / "agent_bucket_summary.parquet"
DEFAULT_GROUP_FILE = BASE_DIR / "分組名單.xlsx"

CANON = {
    # canonical -> synonyms (lowercased for matching)
    "snapshot_date": ["data_date", "snapshot_date", "快照日期", "資料日期", "日期", "date"],
    "collector_id": ["collector_id", "id", "員編", "employee_id", "agent_id"],
    "collector_name": ["collector_name", "name", "姓名", "agent_name", "員工姓名"],
    "team": ["team", "小組", "組別", "帳齡", "age_bucket", "age bucket"],
    "product": ["product", "產品", "finance_type", "product_type", "產品別"],
    "sub_team": ["sub_team", "細部分組", "小隊", "team_name", "組別名稱", "group", "組別"],
    "case_count": ["case_count", "案件數", "cases", "case_cnt", "案件数"],
    "collected_count": ["collected_count", "回收件數", "回收件数", "coll_count"],
    "os_amount": ["os_amount", "os 金額", "os金額", "os_amount_ntd", "os_amt", "outstanding"],
    "collected_amount": ["collected_amount", "回收金額", "回收金额", "collected_amt", "coll_amount"],
    "payable_date_d": ["payable_date_d", "payable_date", "收款截止日", "deadline", "cutoff_date"],
}

METRIC_COLS = ["case_count", "collected_count", "os_amount", "collected_amount"]
DIM_COLS_BASE = ["snapshot_date", "team", "product", "collector_id", "collector_name"]

@st.cache_data(show_spinner=False)
def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)

@st.cache_data(show_spinner=False)
def _read_excel(path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)

def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c: c for c in df.columns}
    lower_map = {c.lower(): c for c in df.columns}

    rename: Dict[str, str] = {}
    for canon, syns in CANON.items():
        for s in syns:
            if s.lower() in lower_map:
                rename[lower_map[s.lower()]] = canon
                break
    out = df.rename(columns=rename).copy()

    # team -> age bucket (business semantics)
    if "team" in out.columns and "age_bucket" not in out.columns:
        out.rename(columns={"team": "age_bucket"}, inplace=True)
    elif "age_bucket" in out.columns and "team" not in out.columns:
        out.rename(columns={"age_bucket": "team"}, inplace=True)  # keep using 'team' column as UI label uses Age Bucket

    # normalize date
    if "snapshot_date" in out.columns:
        out["snapshot_date"] = pd.to_datetime(out["snapshot_date"]).dt.date

    # ensure metrics exist
    for m in METRIC_COLS:
        if m not in out.columns:
            out[m] = 0
        out[m] = pd.to_numeric(out[m], errors="coerce").fillna(0)

    # trim strings
    for c in [c for c in ["collector_id", "collector_name", "team", "product"] if c in out.columns]:
        out[c] = out[c].astype(str).str.strip()

    return out

def _load_agent_summary() -> pd.DataFrame:
    if DEFAULT_AGENT_SUMMARY.exists():
        df = _read_parquet(DEFAULT_AGENT_SUMMARY)
    else:
        st.stop()
    return _canonicalize_columns(df)

def _load_bucket_summary() -> Optional[pd.DataFrame]:
    if DEFAULT_AGENT_BUCKET.exists():
        df = _read_parquet(DEFAULT_AGENT_BUCKET)
        return _canonicalize_columns(df)
    return None

def _detect_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lmap = {c.lower(): c for c in df.columns}
    for k in candidates:
        if k.lower() in lmap:
            return lmap[k.lower()]
    return None

def _load_group_mapping() -> Tuple[pd.DataFrame, str]:
    note = "尚未載入分組名單"
    if DEFAULT_GROUP_FILE.exists():
        gdf = _read_excel(DEFAULT_GROUP_FILE)
    else:
        # 允許使用者上傳
        up = st.sidebar.file_uploader("上傳 分組名單.xlsx / .csv", type=["xlsx", "xls", "csv"], accept_multiple_files=False)
        if up is None:
            return pd.DataFrame(), note
        if str(up.name).lower().endswith("csv"):
            gdf = pd.read_csv(up)
        else:
            gdf = pd.read_excel(up)

    gdf = gdf.copy()
    # 標準化欄位
    id_col = _detect_col(gdf, CANON["collector_id"]) or "collector_id"
    if id_col not in gdf.columns:
        # 嘗試”員編“等常見名稱
        for k in ["員編", "ID", "id", "工號", "emp_id"]:
            if k in gdf.columns:
                id_col = k
                break
    gdf.rename(columns={id_col: "collector_id"}, inplace=True)

    # 小組：若找不到，就將第一欄視為小組名稱
    sub_col = _detect_col(gdf, CANON["sub_team"]) or gdf.columns[0]
    if sub_col == "collector_id":
        # 避免和 id 同欄，退而求其次選擇第二欄
        if len(gdf.columns) > 1:
            sub_col = gdf.columns[1]
    gdf.rename(columns={sub_col: "sub_team"}, inplace=True)

    # 年齡與產品（可選）
    age_col = _detect_col(gdf, CANON.get("team", []) + ["age_bucket", "帳齡", "Age Bucket"])  # 統一到 team=Age Bucket
    if age_col:
        gdf.rename(columns={age_col: "team"}, inplace=True)
    prod_col = _detect_col(gdf, CANON["product"]) or None
    if prod_col:
        gdf.rename(columns={prod_col: "product"}, inplace=True)

    for c in ["collector_id", "sub_team", "team", "product"]:
        if c in gdf.columns:
            gdf[c] = gdf[c].astype(str).str.strip()

    gdf = gdf[[c for c in ["collector_id", "sub_team", "team", "product"] if c in gdf.columns]].dropna(how="all")
    note = f"已載入 分組名單.xlsx · 筆數：{len(gdf):,}"
    return gdf, note

# ==============================
# UI & App
# ==============================

st.set_page_config(page_title="Phone Collection Performance", layout="wide")
st.title("電話催收績效儀表板")

agent_df = _load_agent_summary()
bucket_df = _load_bucket_summary()
group_df, group_note = _load_group_mapping()

# 合併小組映射（若有）
if not group_df.empty and "collector_id" in agent_df.columns:
    agent_df = agent_df.merge(group_df, on="collector_id", how="left")

# 健壯性：確保度量欄存在，避免 KeyError
for m in METRIC_COLS:
    if m not in agent_df.columns:
        agent_df[m] = 0
    agent_df[m] = pd.to_numeric(agent_df[m], errors="coerce").fillna(0)

# 側邊欄
with st.sidebar:
    st.success(group_note, icon="✅")
    snap = st.selectbox("快照日期 (Snapshot Date)", sorted(agent_df["snapshot_date"].dropna().unique()))

    # 帳齡（Age Bucket）
    age_opts = sorted(agent_df["team"].dropna().unique()) if "team" in agent_df.columns else []
    age_sel = st.multiselect("過濾帳齡 (Age Bucket)", age_opts, default=age_opts)

    # 小組（僅當 group 檔有 sub_team 時才提供）
    sub_opts = []
    if "sub_team" in agent_df.columns:
        if age_sel:
            sub_opts = sorted(agent_df.loc[agent_df["team"].isin(age_sel), "sub_team"].dropna().unique())
        else:
            sub_opts = sorted(agent_df["sub_team"].dropna().unique())
        sub_sel = st.multiselect("過濾小組 (Sub-team in M1)", sub_opts, default=sub_opts)
    else:
        st.info("找不到細部分組欄位，將以分包資料推斷顯示，但無法先行篩選。", icon="ℹ️")
        sub_sel = []

    # 產品
    prod_opts = sorted(agent_df["product"].dropna().unique()) if "product" in agent_df.columns else []
    prod_sel = st.multiselect("過濾產品 (Product)", prod_opts, default=prod_opts)

    # 人名關鍵字
    kw = st.text_input("行員姓名搜尋 (Contains)", value="").strip()

# 應用篩選
snap_df = agent_df.loc[agent_df["snapshot_date"] == snap].copy()
if age_sel:
    snap_df = snap_df.loc[snap_df["team"].isin(age_sel)]
if prod_sel:
    snap_df = snap_df.loc[snap_df["product"].isin(prod_sel)]
if "sub_team" in snap_df.columns and sub_sel:
    snap_df = snap_df.loc[snap_df["sub_team"].isin(sub_sel)]
if kw:
    col_name = "collector_name" if "collector_name" in snap_df.columns else None
    if col_name:
        snap_df = snap_df[snap_df[col_name].str.contains(kw, case=False, na=False)]

# KPI 總覽
kpi_cases = int(snap_df["case_count"].sum()) if "case_count" in snap_df.columns else 0
kpi_coll_cnt = int(snap_df["collected_count"].sum()) if "collected_count" in snap_df.columns else 0
kpi_os = float(snap_df["os_amount"].sum()) if "os_amount" in snap_df.columns else 0.0
kpi_coll_amt = float(snap_df["collected_amount"].sum()) if "collected_amount" in snap_df.columns else 0.0
rate = (kpi_coll_cnt / kpi_cases * 100) if kpi_cases else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("案件數", f"{kpi_cases:,}")
c2.metric("回收件數", f"{kpi_coll_cnt:,}")
c3.metric("分包回收率", f"{rate:.2f}%")
c4.metric("回收金額", f"{kpi_coll_amt:,.0f}")

st.markdown("---")

# 小組 / 產品 總覽（所選快照）
summary_cols = [c for c in ["team", "sub_team", "product"] if c in snap_df.columns]
if not summary_cols:
    summary_cols = [c for c in ["team", "product"] if c in snap_df.columns]

# 再次保險：確保 metrics 欄位存在，避免 groupby KeyError
for m in METRIC_COLS:
    if m not in snap_df.columns:
        snap_df[m] = 0

header = (
    snap_df.groupby(summary_cols, dropna=False)[METRIC_COLS]
    .sum()
    .reset_index()
)

st.subheader("小組 / 細部分組 / 產品 總覽（所選快照）")
st.dataframe(header, use_container_width=True)

# 行員明細
st.subheader("行員明細")
cols_detail = [c for c in [
    "collector_id", "collector_name", "team", "sub_team", "product",
    "case_count", "collected_count", "os_amount", "collected_amount"
] if c in snap_df.columns]

# 去重（員編唯一），同員編若多筆則合併
if "collector_id" in snap_df.columns:
    detail = (
        snap_df.groupby([c for c in ["collector_id", "collector_name", "team", "sub_team", "product"] if c in snap_df.columns])[METRIC_COLS]
        .sum()
        .reset_index()
    )
else:
    detail = snap_df[cols_detail].copy()

st.dataframe(detail[cols_detail], use_container_width=True)

# 分包（依收款截止日，若有 bucket 資料）
if bucket_df is not None and not bucket_df.empty:
    st.markdown("---")
    st.subheader("各分包（依收款截止日 payable_date）")
    bdf = bucket_df.copy()
    bdf = bdf[bdf["snapshot_date"] == snap]
    if age_sel:
        bdf = bdf[bdf["team"].isin(age_sel)]
    if prod_sel:
        bdf = bdf[bdf["product"].isin(prod_sel)]
    if "sub_team" in bdf.columns and sub_sel:
        bdf = bdf[bdf["sub_team"].isin(sub_sel)]

    # 可選的分包日期
    if "payable_date_d" in bdf.columns:
        pkg_dates = sorted(bdf["payable_date_d"].dropna().unique())
        if pkg_dates:
            # 讓使用者選擇分包日期（用 selectbox 取代長橫條 tabs）
            sel_pkg = st.selectbox("選擇分包日期", pkg_dates, index=len(pkg_dates)-1)
            bdf = bdf[bdf["payable_date_d"] == sel_pkg]
        else:
            st.info("此快照下沒有可用的分包日期資料。")

    cols = [c for c in ["team", "sub_team", "product", "payable_date_d"] if c in bdf.columns] + METRIC_COLS
    for m in METRIC_COLS:
        if m not in bdf.columns:
            bdf[m] = 0
    pkg_header = bdf.groupby([c for c in ["team", "sub_team", "product"] if c in bdf.columns], dropna=False)[METRIC_COLS].sum().reset_index()
    st.dataframe(pkg_header, use_container_width=True)

    # 明細（以行員列示）
    cols_detail_pkg = [c for c in [
        "collector_id", "collector_name", "team", "sub_team", "product",
        "case_count", "collected_count", "os_amount", "collected_amount"
    ] if c in bdf.columns]
    if "collector_id" in bdf.columns:
        pkg_detail = (
            bdf.groupby([c for c in ["collector_id", "collector_name", "team", "sub_team", "product"] if c in bdf.columns])[METRIC_COLS]
            .sum()
            .reset_index()
        )
    else:
        pkg_detail = bdf[cols_detail_pkg].copy()

    st.dataframe(pkg_detail[cols_detail_pkg], use_container_width=True)
