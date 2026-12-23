"""Bank transaction risk dashboard.   streamlit run app.py"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk.rules import RULES, apply
from ui import BLUE, MUTED, NEUTRAL, ORANGE, header, show, style

OUT = Path(__file__).parent / "output"
st.set_page_config(page_title="Transaction Risk Monitor", page_icon="🏦", layout="wide")
header("Transaction Risk Monitor", "Find suspicious customers, see why they were flagged and tune the monitoring rules. All customers and transactions are simulated.",
       "bank-transaction-risk")
M = json.loads((OUT / "metrics.json").read_text())


@st.cache_data
def load(n: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{n}.parquet")


Q, W = load("queue"), load("weekly")
CAP = M["capacity_per_week"]
over, queue, tune, qual = st.tabs(["Overview", "Alert queue", "Tune the rules", "Does it work?"])

with over:
    weeks = sorted(Q.week.unique())
    now = Q[(Q.week == weeks[-1]) & (Q["rank"] <= CAP)]
    w = W.groupby("week")[["transactions", "amount", "tier3_amount"]].sum()
    m = st.columns(4)
    d = lambda a, b: f"{a / b - 1:+.1%} vs 4 weeks ago"
    m[0].metric("Transactions this week", f"{w.transactions.iloc[-1]:,}", d(w.transactions.iloc[-1], w.transactions.iloc[-5]), delta_color="off")
    m[1].metric("Value moved", f"€{w.amount.iloc[-1] / 1e6:.1f}M", d(w.amount.iloc[-1], w.amount.iloc[-5]), delta_color="off")
    m[2].metric("Sent to tier 3 jurisdictions", f"€{w.tier3_amount.iloc[-1] / 1e3:,.0f}k", d(w.tier3_amount.iloc[-1], w.tier3_amount.iloc[-5]), delta_color="off")
    m[3].metric("Money in on queued alerts", f"€{now.amount_in.sum() / 1e3:,.0f}k", f"{len(now)} alerts", delta_color="off", delta_arrow="off")
    l, r = st.columns(2)
    with l:
        cash = W[(W.channel == "cash") & (W.direction == "in")]
        f = go.Figure(go.Scatter(x=cash.week, y=cash.amount / 1e6, line=dict(color=BLUE, width=2), hovertemplate="%{x|%d %b}: €%{y:.2f}M<extra></extra>"))
        f.update_layout(title="Cash deposits per week (€M)")
        f.update_yaxes(rangemode="tozero")
        show(style(f, 300, legend=False))
    with r:
        c = pd.Series({x.name: int(now[x.code].sum()) for x in RULES}).sort_values()
        c["No rule, model only"] = int((now.rule_hits == 0).sum())
        f = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h", width=0.55, text=c.values, textposition="outside", marker=dict(color=BLUE, cornerradius=4), hoverinfo="skip"))
        f.update_layout(title="Why this week's alerts were raised")
        f.update_xaxes(visible=False, range=[0, max(1, c.max()) * 1.15])
        show(style(f, 300, legend=False))
    st.caption(f"Week starting {pd.Timestamp(weeks[-1]):%d %B %Y}. Changes compare with four weeks earlier because salaries are paid monthly. An alert can hit several rules.")

with queue:
    c = st.columns([1, 1, 1])
    wk = c[0].selectbox("Week", weeks[::-1], format_func=lambda x: f"{pd.Timestamp(x):%d %b %Y}")
    show_n = c[1].slider("Alerts the team can open", 5, 60, CAP, 5)
    only = c[2].multiselect("Rule", [x.name for x in RULES])
    v = Q[(Q.week == wk) & (Q["rank"] <= show_n)]
    if only:
        v = v[v[[x.code for x in RULES if x.name in only]].any(axis=1)]
    st.caption("Click a row to open the case.")
    pick = st.dataframe(v[["rank", "customer_id", "risk", "rules", "reasons", "amount_in", "amount_out"]].round({"risk": 2, "amount_in": 0, "amount_out": 0}), hide_index=True,
                        width="stretch", height=330, on_select="rerun", selection_mode="single-row", key="q",
                        column_config={"rank": "#", "customer_id": "Customer", "risk": st.column_config.ProgressColumn("Risk", format="percent", width="small"), "rules": "Rules hit",
                                       "reasons": st.column_config.TextColumn("What drives the score", width="large"),
                                       "amount_in": st.column_config.NumberColumn("In (€)", format="localized"), "amount_out": st.column_config.NumberColumn("Out (€)", format="localized")})
    if len(v):
        row = v.iloc[pick.selection.rows[0] if pick.selection.rows and pick.selection.rows[0] < len(v) else 0]
        t = load("queue_transactions")
        t = t[t.customer_id == row.customer_id]
        st.markdown(f"### Case {row.customer_id}")
        m = st.columns(5)
        m[0].metric("Risk score", f"{row.risk:.0%}")
        m[1].metric("Money in vs usual week", f"{row.amount_in / max(row.usual_in, 100):,.1f}×")
        m[2].metric("Passed straight through", f"{row.pass_through:.0%}")
        m[3].metric("New senders", int(row.new_senders))
        m[4].metric("Cash near the limit", int(row.near_limit_cash))
        st.markdown(f"**Rules:** {row.rules or 'none, raised by the model only'}  \n**Drivers:** {row.reasons}  \n**Profile:** {row.segment.replace('_', ' ')}, "
                    f"declared income €{row.declared_weekly_income:,.0f} a week, account open {row.account_age_days / 365:.1f} years"
                    + (", politically exposed person" if row.pep else ""))
        g = t.assign(week=t.ts.dt.to_period("W").dt.start_time).pivot_table(index="week", columns="direction", values="amount", aggfunc="sum", fill_value=0)
        f = go.Figure([go.Bar(name="Money in", x=g.index, y=g.get("in"), marker=dict(color=BLUE, cornerradius=3), hovertemplate="€%{y:,.0f}"),
                       go.Bar(name="Money out", x=g.index, y=-g.get("out", 0), marker=dict(color=ORANGE, cornerradius=3), hovertemplate="€%{y:,.0f}")])
        f.add_vrect(x0=pd.Timestamp(wk) - pd.Timedelta(days=3.5), x1=pd.Timestamp(wk) + pd.Timedelta(days=3.5), fillcolor=MUTED, opacity=0.12, line_width=0)
        f.update_layout(title="Weekly money in and out (grey = alert week)", barmode="relative", hovermode="x unified")
        show(style(f, 300))
        this = t[(t.ts >= wk) & (t.ts < pd.Timestamp(wk) + pd.Timedelta(days=7))]
        st.dataframe(this.drop(columns=["customer_id"]), hide_index=True, width="stretch", height=240, column_config={"ts": st.column_config.DatetimeColumn("time", format="D MMM HH:mm")})

with tune:
    st.markdown("Move a threshold and see what it does to workload and to missed cases. Banks call this above-the-line and below-the-line testing.")
    c = st.columns(3)
    p = {"R1": {"deposits": c[0].slider("Structuring: near-limit cash deposits", 1, 6, 3)},
         "R2": {"amount": c[1].slider("Rapid movement: money in (€)", 1000, 20000, 5000, 500), "share": c[2].slider("Rapid movement: share passed on", 0.3, 1.0, 0.8, 0.05),
                "jump": c[0].slider("Rapid movement: times usual", 1, 10, 3)},
         "R3": {"amount": c[1].slider("Tier 3 jurisdictions: sent (€)", 250, 6000, 1500, 250)}, "R5": {"senders": c[2].slider("New senders", 3, 20, 8)}}
    t = load("test_features")

    @st.cache_data
    def score(_t, key: str) -> dict:
        con = duckdb.connect()
        con.register("features", _t)
        hit = apply(con, json.loads(key)).merge(_t[["customer_id", "week", "suspicious"]], on=["customer_id", "week"])
        return {"per_week": len(hit) / _t.week.nunique(), "precision": hit.suspicious.mean() if len(hit) else 0.0, "recall": hit.suspicious.sum() / _t.suspicious.sum(),
                "missed": int(_t.suspicious.sum() - hit.suspicious.sum())}

    a, b = score(t, json.dumps(p)), score(t, "{}")
    m = st.columns(4)
    m[0].metric("Alerts per week", f"{a['per_week']:.0f}", f"{a['per_week'] - b['per_week']:+.0f} vs default", delta_color="inverse")
    m[1].metric("Alerts that are real", f"{a['precision']:.0%}", f"{(a['precision'] - b['precision']) * 100:+.1f} pts vs default")
    m[2].metric("Suspicious weeks caught", f"{a['recall']:.0%}", f"{(a['recall'] - b['recall']) * 100:+.1f} pts vs default")
    m[3].metric("Missed", a["missed"], f"{a['missed'] - b['missed']:+d} vs default", delta_color="inverse")
    xs = np.arange(1, 7)
    r = [score(t, json.dumps({**p, "R1": {"deposits": int(x)}})) for x in xs]
    f = go.Figure([go.Scatter(x=xs, y=[z["precision"] for z in r], name="Alerts that are real", line=dict(color=BLUE, width=2), hovertemplate="%{y:.0%}"),
                   go.Scatter(x=xs, y=[z["recall"] for z in r], name="Suspicious weeks caught", line=dict(color=ORANGE, width=2), hovertemplate="%{y:.0%}")])
    f.update_layout(title="Effect of the structuring threshold, all rules combined", hovermode="x unified")
    f.update_yaxes(tickformat=".0%", rangemode="tozero")
    show(style(f, 300, x="Cash deposits needed to raise an alert"))

with qual:
    a, b = M["at_capacity"]["Rules + model"], M["at_capacity"]["Rules only"]
    st.markdown(f"Tested on **{M['test_weeks']} later weeks** the model never saw, with customers known from training removed. "
                f"Both approaches get the same workload: **{CAP} alerts a week**.")
    m = st.columns(3)
    m[0].metric("Alerts that are real", f"{a['precision']:.0%}", f"rules only: {b['precision']:.0%}", delta_color="off", delta_arrow="off")
    m[1].metric("Suspicious customers found", f"{a['customers_found']:.0%}", f"rules only: {b['customers_found']:.0%}", delta_color="off", delta_arrow="off")
    m[2].metric("Average precision", f"{M['ranking']['Rules + model']['average_precision']:.2f}", f"rules only: {M['ranking']['Rules only']['average_precision']:.2f}", delta_color="off", delta_arrow="off")
    l, r = st.columns(2)
    ty = pd.DataFrame(M["by_typology"]).T.rename(index=lambda s: s.replace("_", " ").capitalize())
    with l:
        f = go.Figure([go.Bar(name="Hit by any rule (98 alerts a week)", x=ty.index, y=ty.caught_by_rules, marker=dict(color=NEUTRAL, cornerradius=4), hovertemplate="%{y:.0%}"),
                       go.Bar(name=f"In the model-ranked queue ({CAP} a week)", x=ty.index, y=ty.in_queue, marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y:.0%}")])
        f.data[0].name = f"Hit by any rule ({M['all_rule_alerts']['per_week']:.0f} alerts a week)"
        f.update_layout(title="Suspicious weeks caught by pattern", bargap=0.3, bargroupgap=0.08)
        f.update_yaxes(tickformat=".0%", range=[0, 1])
        show(style(f))
    with r:
        s = pd.DataFrame(M["segments"]).T.rename(index=lambda s: s.replace("_", " ").capitalize())
        f = go.Figure([go.Bar(name="Share of suspicious cases", x=s.index, y=s.share_of_suspicious, marker=dict(color=NEUTRAL, cornerradius=4), hovertemplate="%{y:.0%}"),
                       go.Bar(name="Share of alerts", x=s.index, y=s.share_of_alerts, marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y:.0%}")])
        f.update_layout(title="Is any customer group over-flagged?", bargap=0.3, bargroupgap=0.08)
        f.update_yaxes(tickformat=".0%")
        show(style(f))
    st.markdown("**Rule quality**")
    st.dataframe(pd.DataFrame(M["by_rule"])[["code", "rule", "alerts", "precision"]].round(3), hide_index=True, width="stretch",
                 column_config={"precision": st.column_config.ProgressColumn("precision", format="percent")})
    st.warning("These figures come from simulated data, where patterns are cleaner than in life. Expect lower numbers on real transactions. "
               "The comparison between methods is the useful part.")
