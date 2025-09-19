from pathlib import Path
path = Path(r'C:\Users\KH00002\AI Coding\電催回推率報表\streamlit_app.py')
text = path.read_text(encoding='utf-8')
start = text.find('def _collect_daily_columns')
if start == -1:
    raise SystemExit('collect function not found')
end = text.find('def render_daily_view', start)
if end == -1:
    raise SystemExit('render daily not found')
new_block = '''def _collect_daily_columns(agent_df: pd.DataFrame) -> List[pd.Timestamp]:
    pay_dates: List[pd.Timestamp] = []
    for col in agent_df.columns:
        if not col.startswith("case_count__"):
            continue
        if agent_df[col].fillna(0).sum() <= 0:
            continue
        raw = col.split("__", 1)[1]
        try:
            pay_dates.append(pd.to_datetime(raw))
        except Exception:
            continue
    unique_dates = sorted({d.normalize() for d in pay_dates})
    return unique_dates


def render_daily_view(agent_df: pd.DataFrame, team: str, product: str, selected_date: pd.Timestamp) -> None:
    st.subheader(f"每日統計與覆核｜資料日期：{selected_date.strftime('%Y-%m-%d')}")

    filtered = _filter_by_team_product(agent_df, team, product)
    if filtered.empty:
        st.info("目前篩選條件下沒有催員資料。")
        return

    available_dates = _collect_daily_columns(filtered)
    if not available_dates:
        st.info("目前篩選條件下沒有每日統計欄位。")
        return

    selected_pay_date = st.selectbox(
        "選擇應收日期",
        available_dates,
        format_func=lambda d: d.strftime("%Y-%m-%d"),
    )
'''
text = text[:start] + new_block + text[end:]
path.write_text(text, encoding='utf-8')
