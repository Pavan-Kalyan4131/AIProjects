"""Q1 Delivery View – BAT Programme  |  streamlit run app_q1.py"""
import io
import json
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).with_name("tracker_data.json")
LOGO_FILE = Path(__file__).parent / "pics" / "Logo.png"
STATUSES  = ["Not started", "On track", "At risk", "Blocked", "Complete"]
S_COLORS  = ["#6B7D9F", "#004F9F", "#EF7D00", "#E72482", "#00B1EB"]
S_TEXT    = ["#fff",    "#fff",    "#fff",    "#fff",    "#fff"]

DELIVERABLES = [
    ("PDDs",                                         1,  8),
    ("Fit & Gap",                                    1,  5),
    ("RTM / Requirements",                           1,  6),
    ("RICEF + Integration Points",                   3, 10),
    ("Risk & Controls",                              4, 11),
    ("Dual Run",                                     7, 13),
    ("Data Requirements + Cross-Stream Integration", 2,  9),
    ("Change Impact Assessment",                     4, 10),
    ("Process Design cross-stream activity",         1,  7),
    ("Scenario Mapping / Testing",                   8, 13),
]
ACT_COLS = ["Activity", "Owner", "Start", "End", "Status", "% complete", "Notes"]
MS_COLS  = ["Milestone", "Owner", "Date", "Status", "Notes"]
DEP_COLS = ["Dependency or blocker", "Waiting on", "Due", "Status", "Impact"]
DEC_COLS = ["Decision / support needed", "Needed from", "By when", "Status", "Notes"]
DATE_COLS = {"Start", "End", "Date", "Due", "By when"}

CSS = """
<style>
* { font-family: "Aptos", "Segoe UI", sans-serif; }
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"] { background: #F7F9FC !important; }
.block-container { padding: 0.7rem 1.5rem 0.5rem !important; max-width: 1700px !important; }
[data-testid="stMainBlockContainer"] { padding-top: 5rem !important; }

.brand-heading { color: #0E2B63; font-size: 1.15rem; font-weight: 800; line-height: 1.25; }
.brand-subtitle { color: #647797; font-size: 0.78rem; margin-top: 3px; }
.brand-meta { color: #647797; font-size: 0.72rem; text-align: right; }
.brand-rule { height: 4px; margin: 0.25rem 0 1rem; background: linear-gradient(90deg, #0E2B63 0 28%, #004F9F 28% 52%, #00B1EB 52% 66%, #EF7D00 66% 78%, #E72482 78% 89%, #7C4D9E 89%); }

[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid #DFE7F1 !important; }
[data-testid="stSidebar"] * { color: #0E2B63 !important; }
[data-testid="stSidebar"] hr { border-color: #E1E8F1 !important; margin: 12px 0 !important; }
[data-testid="stSidebar"] label { font-size: 0.78rem !important; }
[data-testid="stSidebar"] [data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stDateInput"] [data-baseweb="input"] > div {
    background: #FFFFFF !important;
    border-color: #CCD8E7 !important;
}
[data-testid="stSidebar"] [data-testid="stDateInputField"] {
    background: #FFFFFF !important;
    border: 1px solid #CCD8E7 !important;
    color: #0E2B63 !important;
}
[data-testid="stSidebar"] [data-testid="stDateInputField"] * {
    color: #0E2B63 !important;
}
[data-testid="stSidebar"] [data-testid="stDateInput"] input {
    background: #FFFFFF !important;
    color: #0E2B63 !important;
    -webkit-text-fill-color: #0E2B63 !important;
}
[data-testid="stSidebar"] [data-testid="stDateInput"] input::placeholder {
    color: #8291A8 !important;
    -webkit-text-fill-color: #8291A8 !important;
}
[data-testid="stSidebar"] [data-testid="stDateInput"] svg {
    color: #0E2B63 !important;
    fill: #0E2B63 !important;
}
[data-testid="stSidebar"] .stButton button { background: #0E2B63 !important; color: #FFFFFF !important; border: none; border-radius: 4px; font-size: 0.76rem; }
[data-testid="stSidebar"] .stButton button:hover { background: #004F9F !important; }

.page-header { background: #FFFFFF; border: 1px solid #E2E9F2; border-left: 5px solid #E72482; border-radius: 4px; padding: 13px 18px; margin: 2px 0 14px; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 2px 8px rgba(14,43,99,0.04); }
.page-header h2 { color: #0E2B63; margin: 0; font-size: 1.25rem; font-weight: 800; letter-spacing: -0.2px; }
.page-header span { color: #647797; font-size: 0.78rem; }

.stat-row { display: flex; gap: 9px; margin: 10px 0 16px; }
.stat-card { flex: 1; min-width: 0; padding: 13px 15px; display: flex; flex-direction: column-reverse; gap: 5px; border-radius: 4px; box-shadow: 0 2px 7px rgba(14,43,99,0.09); }
.stat-card .label { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.65px; color: rgba(255,255,255,0.88); }
.stat-card .value { font-size: 1.7rem; font-weight: 800; line-height: 1; color: #FFFFFF; }

.section-label { font-size: 0.76rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.8px; color: #0E2B63; margin: 17px 0 7px; display: flex; align-items: center; gap: 9px; }
.section-label::after { content: ''; flex: 1; height: 2px; background: #E5ECF4; }

[data-testid="stExpander"] { background: #FFFFFF !important; border: 1px solid #E1E8F1 !important; border-radius: 5px !important; margin-bottom: 8px !important; box-shadow: 0 1px 5px rgba(14,43,99,0.04); }
[data-testid="stExpander"] summary {
    background: #0E2B63 !important;
    border-left: 4px solid #00B1EB;
    border-radius: 4px 4px 0 0;
    color: #FFFFFF !important;
    font-size: 0.84rem;
    font-weight: 800;
    padding: 10px 13px;
}
[data-testid="stExpander"] summary * { color: #FFFFFF !important; }
[data-testid="stExpander"] summary svg { fill: #FFFFFF !important; }

.stButton > button[kind="primary"] { background: #0E2B63 !important; color: #FFFFFF !important; border: none; border-radius: 4px; font-size: 0.8rem; padding: 7px 18px; font-weight: 700; }
.stButton > button[kind="primary"]:hover { background: #004F9F !important; }
div[data-testid="stExpander"] div[data-testid="column"]:last-child button { background: #E72482 !important; border-color: #E72482 !important; }
div[data-testid="stExpander"] div[data-testid="column"]:last-child button:hover { background: #C01E6E !important; }

[data-testid="stTextInput"] label,
[data-testid="stDateInput"] label,
[data-testid="stSelectbox"] label { font-size: 0.75rem !important; color: #647797 !important; margin-bottom: 3px !important; }
[data-testid="stDataFrame"] { border-radius: 5px; overflow: hidden; border: 1px solid #DFE7F1; }
[data-testid="stDataEditor"] { border: 1px solid #DFE7F1; border-radius: 5px; overflow: hidden; }

.bat-footer { background: #0E2B63; color: #C7D4E5; padding: 10px 18px; font-size: 0.72rem; display: flex; align-items: center; justify-content: space-between; margin-top: 20px; border-radius: 3px 3px 0 0; }
.brand-spectrum { height: 8px; background: linear-gradient(90deg, #004F9F 0 28%, #00B1EB 28% 43%, #EF7D00 43% 56%, #F6B900 56% 65%, #51AD32 65% 76%, #A4C900 76% 84%, #673E8E 84% 92%, #E72482 92%); margin-bottom: 0; }
footer { visibility: hidden; }
[data-testid="stBottom"] { display: none; }
@media (max-width: 700px) {
    .block-container { padding-left: 0.7rem !important; padding-right: 0.7rem !important; }
    .brand-meta { display: none; }
    .page-header { align-items: flex-start; flex-direction: column; gap: 4px; }
    .stat-row { flex-wrap: wrap; }
    .stat-card { flex: 1 1 28%; }
}
</style>
"""


# ── data layer ────────────────────────────────────────────────────────────────
def blank_deliverable(start_iso: str, end_iso: str) -> dict:
    return {
        "owner": "", "team": "", "status": "Not started",
        "client_reviewer": "", "next_review": None,
        "activities": [{"Activity": "[Example] First draft complete", "Owner": "",
                        "Start": start_iso, "End": end_iso,
                        "Status": "Not started", "% complete": 0, "Notes": "Illustrative: overwrite"}],
        "milestones": [], "dependencies": [], "decisions": [],
    }


def default_db() -> dict:
    start = date(2027, 1, 4)
    db = {"programme_start": start.isoformat(), "deliverables": {}, "deliverable_order": []}
    for name, s, e in DELIVERABLES:
        sd = start + timedelta(days=7 * (s - 1))
        ed = start + timedelta(days=7 * e - 3)
        db["deliverables"][name] = blank_deliverable(sd.isoformat(), ed.isoformat())
        db["deliverable_order"].append(name)
    return db


def load_db() -> dict:
    fresh = default_db()
    if DATA_FILE.exists():
        try:
            saved = json.loads(DATA_FILE.read_text())
        except json.JSONDecodeError:
            st.warning("tracker_data.json unreadable – using defaults.")
            return fresh
        # ensure deliverables dict exists
        saved.setdefault("deliverables", {})
        # back-fill order list if missing
        saved["deliverable_order"] = saved.get("deliverable_order") or list(saved["deliverables"].keys())
        for name in fresh["deliverables"]:
            saved["deliverables"].setdefault(name, fresh["deliverables"][name])
            if name not in saved["deliverable_order"]:
                saved["deliverable_order"].append(name)
        return saved
    return fresh


def save_db() -> None:
    DATA_FILE.write_text(json.dumps(st.session_state.db, indent=2, default=str))


def to_df(records: list, cols: list) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=cols)
    for c in cols:
        if c in DATE_COLS:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    if "% complete" in cols:
        df["% complete"] = pd.to_numeric(df["% complete"], errors="coerce").fillna(0).astype(int)
    return df


def to_records(df: pd.DataFrame) -> list:
    clean = df.astype(object).where(df.notna(), None)
    return [{k: (v.isoformat() if isinstance(v, date) else v) for k, v in r.items()}
            for r in clean.to_dict("records") if any(v not in (None, "") for v in r.values())]


def summary_df(db: dict) -> pd.DataFrame:
    rows = []
    for name in db.get("deliverable_order", list(db["deliverables"].keys())):
        d = db["deliverables"][name]
        acts = to_df(d["activities"], ACT_COLS)
        starts, ends = acts["Start"].dropna(), acts["End"].dropna()
        rows.append({
            "Deliverable":     name,
            "Owner":           d["owner"],
            "Status":          d["status"],
            "Start":           min(starts) if len(starts) else None,
            "End":             max(ends)   if len(ends)   else None,
            "% complete":      round(acts["% complete"].mean()) if len(acts) else 0,
            "Client reviewer": d["client_reviewer"],
            "Next client review": pd.to_datetime(d["next_review"]).date() if d["next_review"] else None,
        })
    return pd.DataFrame(rows)


# ── helpers ───────────────────────────────────────────────────────────────────
def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="page-header"><h2>{title}</h2>'
        f'{"<span>" + subtitle + "</span>" if subtitle else ""}</div>',
        unsafe_allow_html=True,
    )


def stat_cards(df: pd.DataFrame) -> None:
    counts = {s: int((df["Status"] == s).sum()) for s in STATUSES}
    # BAT brand colors per status: grey, navy, orange, pink, cyan
    bg = ["#6B7D9F", "#0E2B63", "#EF7D00", "#E72482", "#00B1EB"]
    cards = "".join(
        f'<div class="stat-card" style="background:{bg[i]}">'
        f'<span class="value">{counts[s]}</span>'
        f'<span class="label">{s}</span>'
        f'</div>'
        for i, s in enumerate(STATUSES)
    )
    st.markdown(f'<div class="stat-row">{cards}</div>', unsafe_allow_html=True)


def section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def table_cfg(cols: list) -> dict:
    cfg = {"Status": st.column_config.SelectboxColumn("Status", options=STATUSES)}
    for c in cols:
        if c in DATE_COLS:
            cfg[c] = st.column_config.DateColumn(c, format="DD MMM YY")
    if "% complete" in cols:
        cfg["% complete"] = st.column_config.NumberColumn("% complete", min_value=0, max_value=100, step=5)
    return {k: v for k, v in cfg.items() if k in cols}


def edit_table(label: str, key: str, records: list, cols: list):
    with st.expander(label, expanded=True):
        edited = st.data_editor(
            to_df(records, cols), key=key, num_rows="dynamic",
            hide_index=True, use_container_width=True, column_config=table_cfg(cols),
        )
    return to_records(edited)


def apply_filter(df: pd.DataFrame) -> pd.DataFrame:
    fs = st.session_state.get("filter_start")
    fe = st.session_state.get("filter_end")
    if not fs and not fe:
        return df
    mask = pd.Series([True] * len(df), index=df.index)
    if fs:
        mask &= df["End"].apply(lambda x: x >= fs if pd.notna(x) else False)
    if fe:
        mask &= df["Start"].apply(lambda x: x <= fe if pd.notna(x) else False)
    return df[mask].reset_index(drop=True)


# ── pages ─────────────────────────────────────────────────────────────────────
def page_plan(db: dict) -> None:
    page_header("Q1 Delivery Roadmap", "BAT Programme · Jan – Mar 2027")
    df = summary_df(db)
    df = apply_filter(df)

    fs, fe = st.session_state.get("filter_start"), st.session_state.get("filter_end")
    if fs or fe:
        st.caption(
            f"🔍 Filtered: **{fs.strftime('%d %b %Y') if fs else '—'}** → "
            f"**{fe.strftime('%d %b %Y') if fe else '—'}** · {len(df)} deliverable(s)"
        )

    stat_cards(df)

    # ── Add / Delete deliverables ──
    section_label("Manage deliverables")
    with st.expander("➕ Add / 🗑 Delete deliverables", expanded=False):
        # ── Add row ──
        a1, a2, a3 = st.columns([3, 2, 2])
        new_name  = a1.text_input("Deliverable name", key="new_del_name", placeholder="New deliverable name")
        new_start = a2.date_input("Start", value=None, format="DD/MM/YYYY", key="new_del_start")
        new_end   = a3.date_input("End",   value=None, format="DD/MM/YYYY", key="new_del_end")
        if st.button("➕ Add deliverable", type="primary"):
            n = new_name.strip()
            if not n:
                st.warning("Enter a deliverable name.")
            elif n in db["deliverables"]:
                st.warning(f"'{n}' already exists.")
            else:
                sd = new_start.isoformat() if new_start else date.today().isoformat()
                ed = new_end.isoformat()   if new_end   else date.today().isoformat()
                db["deliverables"][n] = blank_deliverable(sd, ed)
                db["deliverable_order"].append(n)
                save_db()
                st.toast(f"✅ '{n}' added!", icon="➕")
                st.rerun()
        st.divider()
        # ── Delete row ──
        st.markdown('<div style="font-size:0.78rem;font-weight:600;color:#334155;margin-bottom:4px">Delete deliverable</div>', unsafe_allow_html=True)
        d1, d2 = st.columns([4, 1], vertical_alignment="bottom")
        del_name = d1.selectbox("Delete deliverable", [""] + db["deliverable_order"], key="del_name", label_visibility="collapsed")
        st.markdown('<style>div[data-testid="stExpander"] div[data-testid="column"]:last-child button { background: #EF4444 !important; border-color: #EF4444 !important; }</style>', unsafe_allow_html=True)
        if del_name and d2.button("🗑 Delete", use_container_width=True, type="primary", key="del_btn"):
            db["deliverables"].pop(del_name, None)
            db["deliverable_order"] = [n for n in db["deliverable_order"] if n != del_name]
            save_db()
            st.toast(f"🗑 '{del_name}' deleted.", icon="🗑")
            st.rerun()

    # ── Gantt ──
    section_label("Timeline")
    gantt = df.dropna(subset=["Start", "End"]).copy()
    if gantt.empty:
        st.info("No deliverables with dates in the selected range.")
    else:
        order = [n for n in db["deliverable_order"] if n in gantt["Deliverable"].values]
        bars = alt.Chart(gantt).mark_bar(cornerRadius=2, height=18).encode(
            x=alt.X("Start:T", title=None,
                    axis=alt.Axis(format="%d %b", tickCount="week", labelAngle=-30,
                                  grid=True, gridColor="#D6E3F1", labelColor="#6B7D9F",
                                  labelFontSize=11, domainColor="#D6E3F1")),
            x2="End:T",
            y=alt.Y("Deliverable:N", sort=order, title=None,
                    axis=alt.Axis(labelLimit=280, labelFontSize=11, labelColor="#0E2B63",
                                  domainColor="#D6E3F1", tickColor="#D6E3F1")),
            color=alt.Color("Status:N",
                            scale=alt.Scale(domain=STATUSES, range=S_COLORS),
                            legend=alt.Legend(orient="bottom", direction="horizontal",
                                              title=None, labelFontSize=11,
                                              labelColor="#0E2B63", symbolSize=80)),
            opacity=alt.value(0.95),
            tooltip=["Deliverable", "Owner", "Status", "Start", "End", "% complete"],
        )
        pct_text = alt.Chart(gantt).mark_text(
            align="left", dx=6, fontSize=10, fontWeight=600, color="#0E2B63"
        ).encode(
            x="Start:T",
            y=alt.Y("Deliverable:N", sort=order),
            text=alt.Text("% complete:Q", format=".0f"),
        )
        layers = [bars, pct_text]
        reviews = gantt.dropna(subset=["Next client review"])
        if not reviews.empty:
            layers.append(
                alt.Chart(reviews)
                .mark_point(shape="diamond", size=130, filled=True, color="#1E293B")
                .encode(x="Next client review:T", y=alt.Y("Deliverable:N", sort=order),
                        tooltip=["Deliverable", "Client reviewer", "Next client review"])
            )
        st.altair_chart(
            alt.layer(*layers)
            .properties(height=max(260, len(gantt) * 32), background="#FFFFFF")
            .configure_view(strokeWidth=0)
            .configure_axis(domainColor="#D6E3F1"),
            use_container_width=True,
        )

    # ── Editable table ──
    section_label("Deliverable summary — edit inline then save")
    plan_cfg = {
        "Deliverable":     st.column_config.TextColumn("Deliverable", disabled=True),
        "Status":          st.column_config.SelectboxColumn("Status", options=STATUSES),
        "% complete":          st.column_config.NumberColumn("% complete", min_value=0, max_value=100, step=5),
        "Start":               st.column_config.DateColumn("Start", format="DD MMM YY"),
        "End":                 st.column_config.DateColumn("End", format="DD MMM YY"),
        "Next client review":  st.column_config.DateColumn("Next client review", format="DD MMM YY"),
    }
    edited_plan = st.data_editor(
        df, key="plan_editor", hide_index=True,
        use_container_width=True, column_config=plan_cfg,
        disabled=["Deliverable"],
    )

    if st.button("💾 Save Plan", type="primary"):
        for _, row in edited_plan.iterrows():
            d = db["deliverables"][row["Deliverable"]]
            d["owner"]           = row["Owner"]           if pd.notna(row["Owner"])           else ""
            d["status"]          = row["Status"]          if pd.notna(row["Status"])          else "Not started"
            d["client_reviewer"] = row["Client reviewer"] if pd.notna(row["Client reviewer"]) else ""
            d["next_review"]     = row["Next client review"].isoformat() if isinstance(row["Next client review"], date) else None
            acts = to_df(d["activities"], ACT_COLS)
            if not acts.empty:
                if isinstance(row["Start"], date): acts.at[0, "Start"] = row["Start"]
                if isinstance(row["End"],   date): acts.at[0, "End"]   = row["End"]
                if pd.notna(row["% complete"]): acts["% complete"] = int(row["% complete"])
                d["activities"] = to_records(acts)
        save_db()
        st.toast("✅ Plan saved successfully!", icon="💾")
        st.rerun()


def page_deliverable(db: dict) -> None:
    name = st.selectbox("Select deliverable", db["deliverable_order"],
                        label_visibility="collapsed")
    d = db["deliverables"][name]

    # status pill in header
    si   = STATUSES.index(d["status"])
    pill = (f'<span style="background:{S_COLORS[si]};color:#fff;padding:2px 10px;'
            f'border-radius:10px;font-size:0.75rem;font-weight:600">{d["status"]}</span>')
    page_header(f"📄 {name}", "Deliverable plan")
    st.markdown(pill, unsafe_allow_html=True)
    st.write("")

    c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 2])
    owner  = c1.text_input("Owner",           d["owner"],           key=f"own_{name}")
    team   = c2.text_input("Team",            d["team"],            key=f"team_{name}")
    status = c3.selectbox("Overall status", STATUSES, si,          key=f"st_{name}")
    cr     = c4.text_input("Client reviewer", d["client_reviewer"], key=f"cr_{name}")
    nr     = c5.date_input("Next client review date",
                           pd.to_datetime(d["next_review"]).date() if d["next_review"] else None,
                           format="DD/MM/YYYY", key=f"nr_{name}")

    section_label("Activities & milestones")
    acts = edit_table("Key activities", f"act_{name}", d["activities"], ACT_COLS)
    ms   = edit_table("Milestones",     f"ms_{name}",  d["milestones"], MS_COLS)

    section_label("Dependencies & decisions")
    left, right = st.columns(2)
    with left:
        deps = edit_table("Dependencies / blockers",       f"dep_{name}", d["dependencies"], DEP_COLS)
    with right:
        decs = edit_table("Decisions or support needed",    f"dec_{name}", d["decisions"],    DEC_COLS)

    st.write("")
    if st.button("💾 Save", type="primary", key=f"save_{name}"):
        d["owner"]           = owner
        d["team"]            = team
        d["status"]          = status
        d["client_reviewer"] = cr
        d["next_review"]     = nr.isoformat() if nr else None
        d["activities"]      = acts
        d["milestones"]      = ms
        d["dependencies"]    = deps
        d["decisions"]       = decs
        save_db()
        st.toast(f"✅ {name} saved successfully!", icon="💾")
        st.rerun()


def page_export(db: dict) -> None:
    page_header("📥 Export", "Download or restore tracker data")

    def build_excel() -> bytes:
        buf = io.BytesIO()
        sheets = {"Activities": [], "Milestones": [], "Dependencies": [], "Decisions": []}
        key_map = {"Activities": ("activities", ACT_COLS), "Milestones": ("milestones", MS_COLS),
                   "Dependencies": ("dependencies", DEP_COLS), "Decisions": ("decisions", DEC_COLS)}
        for name in db["deliverable_order"]:
            d = db["deliverables"][name]
            for sheet, (key, cols) in key_map.items():
                df = to_df(d[key], cols)
                df.insert(0, "Deliverable", name)
                sheets[sheet].append(df)
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            summary_df(db).to_excel(xw, sheet_name="Plan on a Page", index=False)
            for sheet, parts in sheets.items():
                pd.concat(parts).to_excel(xw, sheet_name=sheet, index=False)
            for ws in xw.book.worksheets:
                for col in ws.columns:
                    ws.column_dimensions[col[0].column_letter].width = min(
                        45, max(12, max(len(str(c.value or "")) for c in col) + 2))
        return buf.getvalue()

    section_label("Download")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Excel snapshot", build_excel(), "Q1_Delivery_Tracker.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    c2.download_button("⬇ JSON backup", json.dumps(db, indent=2, default=str),
                       "tracker_data.json", "application/json", use_container_width=True)

    section_label("Restore")
    up = st.file_uploader("Upload a JSON backup to restore", type="json",
                          label_visibility="collapsed")
    if up and st.button("Restore from backup"):
        st.session_state.db = json.load(up)
        save_db()
        st.toast("✅ Data restored successfully!", icon="📂")
        st.rerun()


# ── main ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Q1 Delivery Tracker · BAT", layout="wide", page_icon="🔵")
st.markdown(CSS, unsafe_allow_html=True)

if "db" not in st.session_state:
    st.session_state.db = load_db()
db = st.session_state.db
if "deliverable_order" not in db:
    db["deliverable_order"] = list(db.get("deliverables", {}).keys())
    save_db()

# ── Brand header ──
logo_col, brand_col, meta_col = st.columns([1.2, 4.8, 2.2], vertical_alignment="center")
with logo_col:
    st.image(str(LOGO_FILE), width=125)
with brand_col:
    st.markdown(
        '<div class="brand-heading">Q1 Programme Delivery</div>'
        '<div class="brand-subtitle">Delivery tracker · January – March 2027</div>',
        unsafe_allow_html=True,
    )
with meta_col:
    st.markdown(
        '<div class="brand-meta">BAT Programme<br>Confidential · Internal Use Only</div>',
        unsafe_allow_html=True,
    )
st.markdown('<div class="brand-rule"></div>', unsafe_allow_html=True)

# ── Sidebar ──
NAV_COLORS = {"Q1 Delivery Roadmap": "#0E2B63", "Deliverable plan": "#E72482", "Export": "#00B1EB"}
with st.sidebar:
    st.image(str(LOGO_FILE), width=150)
    st.markdown(
        '<div style="background:#F1F6FC;border-left:4px solid #00B1EB;padding:9px 12px;margin:5px 0 8px">'
        '<div style="font-size:0.82rem;font-weight:800;color:#0E2B63;letter-spacing:0.2px">BAT Programme</div>'
        '<div style="font-size:0.68rem;color:#647797;margin-top:2px">Q1 Delivery Tracker</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", list(NAV_COLORS.keys()), label_visibility="collapsed")
    nav_html = ""
    for name, color in NAV_COLORS.items():
        is_active = page == name
        bg = "#EEF4FB" if is_active else "transparent"
        border = color if is_active else "transparent"
        fw = "700" if is_active else "500"
        nav_html += (
            f'<div style="display:flex;align-items:center;gap:8px;padding:7px 10px;'
            f'background:{bg};border-left:3px solid {border};margin:1px 0">'
            f'<div style="width:7px;height:7px;border-radius:50%;background:{color};flex-shrink:0"></div>'
            f'<span style="font-size:0.75rem;font-weight:{fw};color:#0E2B63">{name}</span>'
            f'</div>'
        )
    st.markdown(nav_html, unsafe_allow_html=True)
    st.divider()
    st.markdown(
        '<div style="font-size:0.65rem;font-weight:800;color:#6B7D9F;text-transform:uppercase;'
        'letter-spacing:1px;margin-bottom:6px">Filter by date</div>',
        unsafe_allow_html=True,
    )
    filter_start = st.date_input("From", value=None, format="DD/MM/YYYY", key="filter_start")
    filter_end   = st.date_input("To",   value=None, format="DD/MM/YYYY", key="filter_end")
    if filter_start or filter_end:
        if st.button("✕ Clear filter", use_container_width=True):
            st.session_state["filter_start"] = None
            st.session_state["filter_end"]   = None
            st.rerun()

{"Q1 Delivery Roadmap": page_plan, "Deliverable plan": page_deliverable,
 "Export": page_export}[page](db)

# ── Footer ──
st.markdown(
    '<div class="bat-footer">'
    '  <div><strong style="color:#FFFFFF">British American Tobacco</strong>'
    '  &nbsp;·&nbsp; Q1 Programme Delivery Tracker</div>'
    '  <span>Confidential · Internal Use Only</span>'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="brand-spectrum"></div>', unsafe_allow_html=True)
