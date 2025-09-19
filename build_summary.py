# -*- coding: utf-8 -*-
"""
build_summary.py  —  日快照彙整器（繁中註解、完整可貼版）

✅ 核心設計
1) 每個檔案（CSV/XLSX）代表某一個「資料日(data_date)」的快照，從檔名 YYYYMMDD 或欄位 data_date 推斷。
2) 強韌欄位對應（alias mapping）：自動從多種中英文欄位名稱中定位：
   - collector_id（員編 / COLL_ID / COLL_CD / 催員代碼 / 員工編號 ...）
   - collector_name（姓名 / COLL_NAME ...）
   - collected_amount（收款金額 / ACH_AMT / PAID_AMT ...）
   - collected_flag（ACH_FLG / 收款註記 ...）
   - case_id（case_no / contract_no / 案號 ...）
   - payable_date（收款截止日 / 應繳日 / due_date ...）
3) 五日分包（收款截止日/應繳日）匯算：月內落地至 1/5/10/15/20/25（向下取整）。
4) 分組名單《分組名單.xlsx》新版支援：
   - 期待欄位（任一別名）：
     * group_team：『組別名稱/小組/Team』
     * group_segment：『帳齡/Segment』 — 例如 M1/M2/M3（注意：帳齡≠小組）
     * group_product：『產品別/Product』
     * collector_id：『員編/員工編號/COLL_ID/COLL_CD...』
     * collector_name：『姓名/Name』
   - 缺欄位時以『未定義』替代，絕不使流程中斷。
5) 目標檔 Targets 可選：不存在或為空時僅警示，不中斷。
6) NA 安全：所有數值先以字串讀入，統一 to_numeric(errors='coerce')。

📦 產出
- agent_summary.parquet  （個人 × 日期）
- team_summary.parquet   （帳齡 × 產品別 × 小組 × 日期）
- agent_bucket_summary.parquet（個人 × 分包 × 日期）

⚙️ 執行範例（PowerShell）：
python .\build_summary.py \
  --daily   "C:\\Users\\KH00002\\AI Coding\\電催回推率報表\\每日資料底稿" \
  --targets "C:\\Users\\KH00002\\AI Coding\\電催回推率報表\\Targets.xlsx" \
  --group   "C:\\Users\\KH00002\\AI Coding\\電催回推率報表\\分組名單.xlsx"

作者：為配合實務調整而寫
"""

from __future__ import annotations
import argparse
import re
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# -----------------------------
# 基本設定
# -----------------------------
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 200)


# -----------------------------
# 工具：安全讀檔
# -----------------------------
def _read_table(path: Path) -> pd.DataFrame:
    """以最大相容性讀 CSV 或 Excel，全部先當字串，避免 dtype 問題。"""
    try:
        if path.suffix.lower() in [".csv", ".txt"]:
            # 嘗試以 utf-8-sig，其次 big5、cp950
            for enc in ["utf-8-sig", "utf-8", "cp950", "big5", "latin1"]:
                try:
                    df = pd.read_csv(path, dtype=str, low_memory=False, encoding=enc)
                    return df
                except Exception:
                    continue
            # 最後一次不指定 encoding
            df = pd.read_csv(path, dtype=str, low_memory=False)
            return df
        else:
            # Excel：優先第一個 sheet
            df = pd.read_excel(path, dtype=str, engine="openpyxl")
            return df
    except Exception as e:
        raise RuntimeError(f"讀檔失敗: {path.name} — {e}")


# -----------------------------
# 欄位標準化與對應
# -----------------------------
COLLECTOR_ID_ALIASES = {
    "collector_id", "collector", "collector code", "coll_id", "coll_cd", "coll_code",
    "員編", "員工編號", "催員代碼", "催員編碼", "employee_id", "emp_id"
}
COLLECTOR_NAME_ALIASES = {"collector_name", "coll_name", "姓名", "催員", "name", "emp_name"}
COLLECTED_FLAG_ALIASES = {"ach_flg", "ach_flag", "收款註記", "paid_flag", "is_collected"}
COLLECTED_AMT_ALIASES = {"collected_amount", "paid_amt", "ach_amt", "收款金額", "repaid_amt", "回收金額"}
CASE_ID_ALIASES = {"case_id", "case_no", "contract_no", "acct_id", "案號", "合約號"}
DATA_DATE_ALIASES = {"data_date", "資料日期", "快照日", "snapshot_date"}
PAYABLE_DATE_ALIASES = {"payable_date", "due_date", "payment_due_date", "收款截止日", "應繳日", "pay end date", "收款止日"}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1) 欄位名全小寫、移除前後空白
    df.columns = [str(c).strip().lower() for c in df.columns]

    # 2) 去除全空列
    df = df.dropna(how="all")

    # 3) 去除所有欄位皆空字串的列
    if not df.empty:
        if df.columns.size:
            df = df[~df.apply(lambda r: (r.astype(str).str.strip() == "").all(), axis=1)]

    return df


def _first_existing(df: pd.DataFrame, alias_set: set) -> Optional[str]:
    for c in df.columns:
        if c in alias_set:
            return c
    return None


# -----------------------------
# 推斷 data_date（檔名或欄位）
# -----------------------------
def _infer_data_date(path: Path, df: pd.DataFrame) -> Optional[date]:
    # 1) 欄位找 data_date
    col = _first_existing(df, DATA_DATE_ALIASES)
    if col is not None:
        try:
            s = pd.to_datetime(df[col].dropna().astype(str).str[:10], errors="coerce").dt.date
            # 取眾數或最後一個有效值
            vals = s.dropna()
            if not vals.empty:
                return vals.iloc[-1]
        except Exception:
            pass
    # 2) 檔名找 YYYYMMDD
    m = re.search(r"(20\d{6})", path.stem)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d").date()
        except Exception:
            return None
    return None


# -----------------------------
# 收款截止日 → 五日分包（1/5/10/15/20/25，向下取整）
# -----------------------------
def _bucketize_five_day(d: pd.Series) -> pd.Series:
    """將日期落在同月的 1/5/10/15/20/25 段；缺值回傳 NaT。"""
    dt = pd.to_datetime(d, errors="coerce")
    day = dt.dt.day
    # 將日子映射到 1/5/10/15/20/25
    cut = pd.cut(
        day,
        bins=[-1, 1, 5, 10, 15, 20, 25, 31],
        labels=[1, 1, 5, 10, 15, 20, 25],
        include_lowest=True,
        right=True,
    ).astype("float")
    # 用 cut 後的值組回當月
    res = pd.to_datetime({
        "year": dt.dt.year,
        "month": dt.dt.month,
        "day": cut.fillna(np.nan)
    }, errors="coerce")
    return res


# -----------------------------
# 單日快照 → 個人彙整 / 分包彙整
# -----------------------------
def _process_snapshot(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, date]:
    """回傳 (agent_daily, agent_bucket, snapshot_date)。若欄位不足會丟出例外。"""
    raw = _read_table(path)
    df = _normalize_columns(raw)

    data_dt = _infer_data_date(path, df)
    if data_dt is None:
        raise RuntimeError("無法推斷資料日期(data_date)，請確認檔名含 YYYYMMDD 或資料內含 data_date 欄位。")

    # 對應關鍵欄位
    cid_col = _first_existing(df, COLLECTOR_ID_ALIASES)
    if cid_col is None:
        raise KeyError("collector_id 欄位缺失（員編/催員代碼/EMP_ID 等），請確認輸入欄位名稱。")

    cname_col = _first_existing(df, COLLECTOR_NAME_ALIASES)
    flag_col = _first_existing(df, COLLECTED_FLAG_ALIASES)
    amt_col = _first_existing(df, COLLECTED_AMT_ALIASES)
    case_col = _first_existing(df, CASE_ID_ALIASES)
    pay_col = _first_existing(df, PAYABLE_DATE_ALIASES)

    # 數值欄位處理
    if amt_col is not None:
        amt = pd.to_numeric(df[amt_col].str.replace(",", "", regex=False), errors="coerce")
    else:
        amt = pd.Series(0.0, index=df.index)

    if flag_col is not None:
        flg = df[flag_col].astype(str).str.strip().str.upper()
        is_paid = flg.isin(["1", "Y", "TRUE", "T"])
    else:
        # 無旗標，用金額>0 判斷
        is_paid = (amt.fillna(0) > 0)

    # case id（若無則用索引代替，僅供件數統計）
    if case_col is not None:
        case_id = df[case_col].astype(str)
    else:
        case_id = pd.Series(df.index.astype(str), index=df.index)

    # 應繳/收款截止日（用來做五日分包）
    if pay_col is not None:
        payable_dt = pd.to_datetime(df[pay_col], errors="coerce")
    else:
        payable_dt = pd.NaT

    out = pd.DataFrame({
        "collector_id": df[cid_col].astype(str).str.strip(),
        "collector_name": df[cname_col].astype(str).str.strip() if cname_col else "",
        "case_id": case_id,
        "collected_amount": amt.fillna(0.0),
        "is_collected": is_paid.fillna(False),
        "payable_date": payable_dt,
    })

    out["data_date"] = pd.Timestamp(data_dt)

    # --- 個人日彙總
    daily = (
        out.groupby(["data_date", "collector_id", "collector_name"], dropna=False, as_index=False)
           .agg(
               total_cases=("case_id", "nunique"),
               collected_cases=("is_collected", "sum"),
               collected_amount=("collected_amount", "sum"),
           )
    )

    # --- 個人×分包彙總
    out["payable_date_bucket"] = _bucketize_five_day(out["payable_date"])
    bucket = (
        out.dropna(subset=["payable_date_bucket"])  # 沒有截止日的件不進分包計算
           .assign(payable_date_d=lambda d: d["payable_date_bucket"].dt.date)
           .groupby(["data_date", "collector_id", "collector_name", "payable_date_d"], as_index=False)
           .agg(
               case_count=("case_id", "nunique"),
               collected_count=("is_collected", "sum"),
           )
    )
    bucket["bucket_rate"] = (bucket["collected_count"] / bucket["case_count"]).replace([np.inf, -np.inf], np.nan)

    return daily, bucket, data_dt


# -----------------------------
# 分組名單載入（新版）
# -----------------------------
def _load_group_mapping(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not path.exists():
        print(f"[WARN] Group file not found: {path}")
        return pd.DataFrame(columns=["collector_id", "collector_name", "group_segment", "group_product", "group_team"])  # 空表

    df = _read_table(path)
    df = _normalize_columns(df)

    # 欄位映射
    cid = _first_existing(df, COLLECTOR_ID_ALIASES) or "collector_id"
    cname = _first_existing(df, COLLECTOR_NAME_ALIASES) or "collector_name"

    # 組織欄位：
    seg = None
    for k in ["帳齡", "segment", "帳齡別", "age_bucket", "group_segment"]:
        if k.lower() in df.columns:
            seg = k.lower(); break
    prod = None
    for k in ["產品別", "product", "group_product"]:
        if k.lower() in df.columns:
            prod = k.lower(); break
    team = None
    for k in ["組別名稱", "小組", "team", "group_team"]:
        if k.lower() in df.columns:
            team = k.lower(); break

    # 確保所有欄位存在
    for need_col, default in [(cid, ""), (cname, ""), (seg or "group_segment", "未定義"), (prod or "group_product", "未定義"), (team or "group_team", "未定義")]:
        if need_col not in df.columns:
            df[need_col] = default

    out = pd.DataFrame({
        "collector_id": df[cid].astype(str).str.strip(),
        "collector_name": df[cname].astype(str).str.strip(),
        "group_segment": df[(seg or "group_segment")].astype(str).str.strip().replace({"": "未定義", np.nan: "未定義"}),
        "group_product": df[(prod or "group_product")].astype(str).str.strip().replace({"": "未定義", np.nan: "未定義"}),
        "group_team": df[(team or "group_team")].astype(str).str.strip().replace({"": "未定義", np.nan: "未定義"}),
    })

    out = out.dropna(subset=["collector_id"])  # 至少要有員編
    out = out[out["collector_id"].str.len() > 0]
    out = out.drop_duplicates(subset=["collector_id"], keep="last")

    print(f"[INFO] Group mapping loaded: {path.name} · rows={len(out)}")
    return out


# -----------------------------
# 目標檔（可選）
# -----------------------------
TARGET_ID_ALIASES = COLLECTOR_ID_ALIASES
TARGET_AMT_ALIASES = {"target_amount", "目標金額", "kpi_target", "target", "目標"}
TARGET_DATE_ALIASES = {"target_date", "data_date", "日期", "ym", "月份", "kpi_ym"}


def _load_targets(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not path.exists():
        print(f"[WARN] Targets not found/empty: {path}")
        return pd.DataFrame(columns=["collector_id", "target_date", "target_amount"])  # 空表

    df = _read_table(path)
    df = _normalize_columns(df)

    id_col = _first_existing(df, TARGET_ID_ALIASES)
    amt_col = _first_existing(df, TARGET_AMT_ALIASES)
    date_col = _first_existing(df, TARGET_DATE_ALIASES)

    if id_col is None or amt_col is None:
        print(f"[WARN] Targets 欄位不足（需要員編與目標金額）。檔案：{path}")
        return pd.DataFrame(columns=["collector_id", "target_date", "target_amount"])  # 空表

    out = pd.DataFrame({
        "collector_id": df[id_col].astype(str).str.strip(),
        "target_amount": pd.to_numeric(df[amt_col].astype(str).str.replace(",", ""), errors="coerce").fillna(0.0),
    })

    if date_col is not None:
        # 同時支援 YYYY-MM-DD 與 YYYYMM、YYYY-MM
        s = df[date_col].astype(str).str.strip()
        parse1 = pd.to_datetime(s, errors="coerce")
        parse2 = pd.to_datetime(s.str.replace("/", "-").str.replace(r"^(\d{4})(\d{2})$", r"\1-\2-01", regex=True), errors="coerce")
        out["target_date"] = parse1.fillna(parse2)
    else:
        out["target_date"] = pd.NaT

    out = out.dropna(subset=["collector_id"]).drop_duplicates()
    return out


# -----------------------------
# 主流程
# -----------------------------
@dataclass
class Args:
    daily: Path
    targets: Optional[Path]
    group: Optional[Path]
    outdir: Path


def main():
    parser = argparse.ArgumentParser(description="Build daily/agent/team/bucket summaries from snapshots")
    parser.add_argument("--daily", required=True, type=str, help="每日資料底稿資料夾路徑")
    parser.add_argument("--targets", required=False, type=str, default=None, help="Targets.xlsx（可選）")
    parser.add_argument("--group", required=False, type=str, default=None, help="分組名單.xlsx（可選，但強烈建議提供）")
    parser.add_argument("--outdir", required=False, type=str, default=None, help="輸出資料夾，預設為 --daily 的上層")

    ns = parser.parse_args()

    daily_dir = Path(ns.daily)
    outdir = Path(ns.outdir) if ns.outdir else daily_dir.parent
    targets_path = Path(ns.targets) if ns.targets else None
    group_path = Path(ns.group) if ns.group else None

    print("Starting data build process for daily snapshots...")
    print(f"[INFO] Daily folder: {daily_dir}")

    if not daily_dir.exists():
        raise FileNotFoundError(f"每日資料底稿不存在: {daily_dir}")

    # 列出檔案
    daily_files = sorted([p for p in daily_dir.iterdir() if p.is_file() and not p.name.startswith("~")])
    print("[INFO] Daily files:")
    for p in daily_files:
        print(f"   - {p.name}")

    # 載入分組名單/目標
    group_df = _load_group_mapping(group_path) if group_path else _load_group_mapping(Path(outdir, "分組名單.xlsx"))
    targets_df = _load_targets(targets_path) if targets_path else _load_targets(Path(outdir, "Targets.xlsx"))

    if targets_df.empty:
        print(f"[WARN] Targets not found/empty: {targets_path or Path(outdir, 'Targets.xlsx')}")

    all_daily: List[pd.DataFrame] = []
    all_bucket: List[pd.DataFrame] = []

    for path in daily_files:
        try:
            print(f"\nProcessing snapshot for: {path.name}")
            daily, bucket, snap_dt = _process_snapshot(path)
            print(f"  - Rows: {len(daily)} | Snapshot: {snap_dt}")
            all_daily.append(daily)
            all_bucket.append(bucket)
        except KeyError as ke:
            print(f"  [ERROR] {path.name}: {ke}")
        except Exception as e:
            print(f"  [ERROR] {path.name}: {e}")

    if not all_daily:
        print("[WARN] No agent summaries generated. Nothing to save.")
        return

    agent_daily = pd.concat(all_daily, ignore_index=True)

    # 併入分組名單（以 collector_id join）
    if not group_df.empty:
        agent_daily = agent_daily.merge(
            group_df,
            on=["collector_id"],
            how="left",
        )
    else:
        # 若沒有分組名單，補上未定義
        agent_daily["group_segment"] = "未定義"
        agent_daily["group_product"] = "未定義"
        agent_daily["group_team"] = "未定義"

    # 併入目標（如有）— 若 target_date 給到月，這裡可按月對齊；先用員編直連
    if not targets_df.empty:
        agent_daily = agent_daily.merge(
            targets_df[["collector_id", "target_amount", "target_date"]],
            on="collector_id",
            how="left",
        )

    # team summary（帳齡×產品別×小組×日期）
    team_daily = (
        agent_daily
        .groupby(["data_date", "group_segment", "group_product", "group_team"], as_index=False)
        .agg(
            total_cases=("total_cases", "sum"),
            collected_cases=("collected_cases", "sum"),
            collected_amount=("collected_amount", "sum"),
        )
    )

    # 分包彙整
    if all_bucket:
        agent_bucket = pd.concat(all_bucket, ignore_index=True)
    else:
        agent_bucket = pd.DataFrame(columns=["data_date", "collector_id", "collector_name", "payable_date_d", "case_count", "collected_count", "bucket_rate"])  # 空表

    # --- 品質檢查輸出
    qa = (
        agent_daily.groupby("data_date", as_index=True)["collected_amount"].sum().sort_index()
    )
    print("[QA] total_collected_amount by data_date:")
    print(qa)

    # --- 存檔
    agent_path = outdir / "agent_summary.parquet"
    team_path = outdir / "team_summary.parquet"
    bucket_path = outdir / "agent_bucket_summary.parquet"

    print(f"Saving agent summary to: {agent_path}")
    agent_daily.to_parquet(agent_path, index=False)
    print(f"Saving team summary to: {team_path}")
    team_daily.to_parquet(team_path, index=False)
    print(f"Saving agent bucket summary to: {bucket_path}")
    agent_bucket.to_parquet(bucket_path, index=False)

    # 範圍摘要
    dts = pd.to_datetime(agent_daily["data_date"]).dt.date
    print("\nBuild process finished successfully!")
    print(f"Total rows in agent summary: {len(agent_daily)}")
    if not dts.empty:
        print(f"Date range in agent summary: {dts.min()} to {dts.max()}")


if __name__ == "__main__":
    main()
