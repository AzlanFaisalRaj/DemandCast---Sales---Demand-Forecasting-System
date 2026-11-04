"""DemandCast dashboard (dark theme): pick a store and item, see history, a 4-12 week
forecast, the 80% prediction interval and a suggested order quantity.

Run:  streamlit run app/app.py
The app only reads pre-computed files (data/forecasts.parquet, data/labels.json,
results/*.csv); no model is trained at runtime. Store and item names are demo labels:
the dataset itself only has IDs.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="DemandCast", page_icon="📦", layout="wide")

BG, PANEL, TXT, MUTED, GRID = "#0B1A20", "#112A31", "#E8F1F3", "#8FB0B8", "#1F3C45"
TEAL, AMBER, CORAL = "#4FD1C5", "#F5B544", "#FF7A59"
FONT = "Figtree, 'Segoe UI', system-ui, sans-serif"
DISPLAY = f"'Bricolage Grotesque', {FONT}"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Figtree:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: {FONT}; }}
.stApp {{ background: {BG}; color: {TXT}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.stAppDeployButton, #MainMenu, footer {{ display: none !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}
section[data-testid="stSidebar"] {{ background: #0E2229; border-right: 1px solid {GRID}; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-family: {DISPLAY}; letter-spacing: -0.01em; }}
.hero h1 {{ font-family: {DISPLAY}; font-weight: 800; font-size: clamp(2.3rem, 5vw, 3.5rem); letter-spacing: -0.035em;
  line-height: 1.02; margin: 0 0 .5rem; padding: 0; color: {TXT}; }}
.hero p {{ font-size: 1.08rem; color: {MUTED}; max-width: 42rem; margin: 0 0 1.6rem; line-height: 1.5; }}
.pick {{ font-family: {DISPLAY}; font-weight: 800; font-size: clamp(1.4rem, 3vw, 2rem); letter-spacing: -0.02em; line-height: 1.15; }}
.pick-id {{ color: {MUTED}; font-size: .9rem; margin: .2rem 0 1rem; }}
.order {{ position: relative; background: {AMBER}; color: #1C1403; border-radius: 16px; padding: 1.6rem 1.5rem 1.3rem;
  box-shadow: 0 14px 40px rgba(0,0,0,.45); }}
.order::before {{ content: ""; position: absolute; top: 14px; right: 16px; width: 14px; height: 14px; border-radius: 50%; background: {BG}; }}
.order .lbl {{ font-size: .95rem; font-weight: 600; color: #4A3408; margin-bottom: .2rem; }}
.order .big {{ font-family: {DISPLAY}; font-weight: 800; font-size: clamp(2.8rem, 6vw, 3.8rem); line-height: 1; letter-spacing: -0.03em; }}
.order .big small {{ font-size: 1.1rem; font-weight: 600; margin-left: .35rem; letter-spacing: 0; }}
.order .why {{ margin: .9rem 0 1rem; font-size: .95rem; line-height: 1.5; color: #3A2A06; }}
.chip {{ display: inline-block; border-radius: 999px; padding: .28rem .8rem; font-size: .85rem; font-weight: 600; }}
.chip.go {{ background: {BG}; color: {AMBER}; }}
.chip.ok {{ background: #0E3B38; color: #7DF0E4; }}
.order hr {{ border: 0; border-top: 1px dashed rgba(28,20,3,.35); margin: 1.1rem 0 .9rem; }}
.facts {{ display: flex; justify-content: space-between; gap: 1rem; }}
.facts div {{ font-size: .85rem; color: #4A3408; }}
.facts b {{ display: block; font-size: 1.4rem; color: #1C1403; font-family: {DISPLAY}; }}
.strip {{ display: flex; flex-wrap: wrap; margin: .4rem 0 1.4rem; }}
.strip div {{ flex: 1 1 180px; padding: .2rem 1.4rem; border-left: 3px solid {GRID}; }}
.strip div:first-child {{ border-left-color: {AMBER}; }}
.strip div:first-child b {{ color: {AMBER}; }}
.strip b {{ display: block; font-family: {DISPLAY}; font-size: 2.3rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }}
.strip span {{ color: {MUTED}; font-size: .95rem; }}
button[data-baseweb="tab"] {{ font-weight: 600; font-size: 1rem; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {AMBER}; }}
div[data-baseweb="tab-highlight"] {{ background-color: {AMBER}; height: 3px; }}
.note {{ color: {MUTED}; font-size: .9rem; line-height: 1.5; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def show(fig):
    """st.plotly_chart across Streamlit versions (width API changed in newer releases)."""
    try:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def style(fig, height=420):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=TXT, size=14), margin=dict(t=30, l=10, r=10, b=10),
                      legend=dict(orientation="h", y=1.1, x=0),
                      hoverlabel=dict(font_family=FONT, bgcolor=PANEL, bordercolor=GRID, font_color=TXT))
    fig.update_xaxes(showgrid=False, linecolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def natural_key(name):
    prefix, _, num = name.rpartition("_")
    return (prefix, int(num)) if num.isdigit() else (name, 0)


@st.cache_data
def load_data():
    hist = pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["date", "store_id", "item_id", "sales"])
    fc = pd.read_parquet(ROOT / "data" / "forecasts.parquet")
    comp = pd.read_csv(ROOT / "results" / "final_model_comparison.csv")
    groups = pd.read_csv(ROOT / "results" / "error_by_volume_group.csv", index_col=0)
    lgb100 = pd.read_csv(ROOT / "results" / "lightgbm_backtest_results.csv")
    base100 = pd.read_csv(ROOT / "results" / "baseline_results.csv")
    labels_path = ROOT / "data" / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    return hist, fc, comp, groups, lgb100, base100, labels


def suggested_order(fc_item, lead_time_days, review_days, current_stock):
    """Order = sum of daily P90 forecasts over (lead time + review period) - current stock, min 0.

    Summing daily P90s is deliberately conservative: it assumes every day lands
    in its high case at the same time.
    """
    days = int(lead_time_days + review_days)
    need = float(fc_item["p90"].head(days).sum())
    return max(0.0, need - current_stock), need, days


hist, fc, comp, groups, lgb100, base100, labels = load_data()
store_names, item_names = labels.get("stores", {}), labels.get("items", {})
coverage = lgb100["coverage"].mean()
lgb_wape = lgb100["wape"].mean()
base_wape = base100.loc[base100["model"] == "Seasonal-Naive", "wape"].mean()

st.markdown("""<div class="hero"><h1>DemandCast</h1>
<p>See how much of any item a store will sell over the next 4 to 12 weeks, as a range instead of a single guess,
and how much to order to cover it.</p></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("What are you planning?")
    store = st.selectbox("Store", sorted(fc["store_id"].unique(), key=natural_key),
                         format_func=lambda s: store_names.get(s, s))
    item = st.selectbox("Item", sorted(fc["item_id"].unique(), key=natural_key),
                        format_func=lambda i: item_names.get(i, i))
    weeks = st.slider("Weeks to forecast", 4, 12, 8)
    st.subheader("Your ordering setup")
    lead_time = st.number_input("Days until an order arrives", 0, 60, 14)
    review = st.number_input("Days the order should last", 1, 60, 7)
    stock = st.number_input("Units in stock now", 0, 100000, 0)

tab_fc, tab_cmp, tab_grp, tab_about = st.tabs(["Forecast", "Model comparison", "Error by volume group", "About"])

with tab_fc:
    f = fc[(fc["store_id"] == store) & (fc["item_id"] == item)].sort_values("date").head(weeks * 7)
    h = hist[(hist["store_id"] == store) & (hist["item_id"] == item)].sort_values("date").tail(120)
    order, need, days = suggested_order(f, lead_time, review, stock)
    used = min(days, len(f))
    chip = ('<span class="chip ok">Stock covers the high case, no order needed</span>' if order == 0
            else '<span class="chip go">Order this amount now</span>')
    why = (f"Covers the next {used} days at the high-demand case ({need:,.0f} units), "
           f"minus {stock:,} units already in stock.")

    st.markdown(f'<div class="pick">{item_names.get(item, item)} at {store_names.get(store, store)}</div>'
                f'<div class="pick-id">{store} / {item}</div>', unsafe_allow_html=True)
    left, right = st.columns([2.1, 1], gap="large")
    with right:
        st.markdown(f"""<div class="order"><div class="lbl">Suggested order</div>
<div class="big">{order:,.0f}<small>units</small></div>
<div class="why">{why}</div>{chip}<hr>
<div class="facts"><div><b>{f['p50'].sum():,.0f}</b>expected in {weeks} weeks</div>
<div><b>{f['p90'].head(used).sum():,.0f}</b>high case, {used} days</div></div></div>""", unsafe_allow_html=True)
        if days > len(f):
            st.warning(f"Your lead time and order cover add up to {days} days, but the forecast is {len(f)} days. "
                       "Raise the weeks to forecast.")
        st.download_button("Download this forecast (CSV)", f[["date", "p10", "p50", "p90"]].round(1).to_csv(index=False),
                           file_name=f"forecast_{store}_{item}.csv", mime="text/csv")
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["date"], y=h["sales"], name="Past sales", line=dict(color=TEAL, width=2)))
        fig.add_trace(go.Scatter(x=f["date"], y=f["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["date"], y=f["p10"], fill="tonexty", fillcolor="rgba(245,181,68,0.22)",
                                 line=dict(width=0), name="80% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["date"], y=f["p50"], name="Expected sales", line=dict(color=AMBER, width=2.8)))
        start = f["date"].min()
        fig.add_shape(type="line", x0=start, x1=start, y0=0, y1=1, yref="paper", line=dict(color=MUTED, dash="dot"))
        fig.add_annotation(x=start, y=1, yref="paper", text="forecast starts", showarrow=False, xanchor="left",
                           font=dict(color=MUTED, size=12))
        fig.update_layout(hovermode="x unified", yaxis_title="Units sold per day")
        show(style(fig))
        st.markdown(f'<p class="note">The shaded band is the 80% range. In backtests it held the real sales '
                    f'{coverage:.0f}% of the time, so treat it as slightly narrow. '
                    f'The forecast assumes no promotion and the last known price.</p>', unsafe_allow_html=True)

    wk = f.assign(week=((f["date"] - f["date"].min()).dt.days // 7) + 1).groupby("week").agg(
        start=("date", "min"), low=("p10", "sum"), expected=("p50", "sum"), high=("p90", "sum")).reset_index()
    st.subheader("Week by week")
    fig = go.Figure(go.Bar(x=[f"Week {w}" for w in wk["week"]], y=wk["expected"], marker_color=TEAL,
                           error_y=dict(type="data", symmetric=False, array=wk["high"] - wk["expected"],
                                        arrayminus=wk["expected"] - wk["low"], color=MUTED, thickness=1.5),
                           hovertemplate="%{x}: %{y:,.0f} units expected<extra></extra>"))
    fig.update_layout(yaxis_title="Units per week", bargap=0.35)
    show(style(fig, 320))
    with st.expander("See the weekly numbers"):
        tbl = wk.assign(Starts=wk["start"].dt.strftime("%Y-%m-%d")).rename(columns={
            "week": "Week", "low": "Low", "expected": "Expected", "high": "High"})
        st.dataframe(tbl[["Week", "Starts", "Low", "Expected", "High"]].round(0), hide_index=True)
        st.caption("Low and High add up the daily 10th and 90th percentiles. That is a wide, conservative range for "
                   "a weekly total, not a calibrated 80% interval for the sum.")

with tab_cmp:
    st.markdown(f"""<div class="strip"><div><b>{lgb_wape:.1f}%</b><span>LightGBM error (WAPE), all 100 series</span></div>
<div><b>{base_wape:.1f}%</b><span>Seasonal-naive baseline error</span></div>
<div><b>{(base_wape - lgb_wape) / base_wape * 100:.0f}% lower</b><span>error than the baseline</span></div></div>""",
                unsafe_allow_html=True)
    c = comp.sort_values("WAPE", ascending=False)
    colors = [AMBER if m == "LightGBM" else "#3F7A85" for m in c["model"]]
    fig = go.Figure(go.Bar(x=c["WAPE"], y=c["model"], orientation="h", marker_color=colors,
                           text=[f"{v:.1f}%" for v in c["WAPE"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    base_row = comp.loc[comp["model"] == "Seasonal-Naive", "WAPE"].iloc[0]
    fig.add_shape(type="line", x0=base_row, x1=base_row, y0=0, y1=1, yref="paper", line=dict(color=CORAL, dash="dash"))
    fig.add_annotation(x=base_row, y=1.04, yref="paper", text="baseline", showarrow=False, font=dict(color=CORAL, size=12))
    fig.update_layout(xaxis_title="Average error (WAPE %), lower is better", margin=dict(r=40, t=30))
    show(style(fig, 380))
    table = comp[["model", "MAE", "sMAPE", "WAPE", "improvement_vs_seasonal_naive_pct"]].rename(
        columns={"model": "Model", "improvement_vs_seasonal_naive_pct": "Better than baseline (%)"})
    st.dataframe(table.round(2), hide_index=True)
    st.markdown('<p class="note">Walk-forward backtest, 56-day horizon, 5 folds, the same 10 series (store_1, items 1 to 10) '
                'for every model. LightGBM and Prophet + holidays + promo see the planned promo flag. SARIMA, plain Prophet '
                'and the baselines do not. Holidays added nothing beyond promo in the Prophet test.</p>', unsafe_allow_html=True)

with tab_grp:
    st.markdown("Which items are hardest to forecast? Items are grouped by how much they sell.")
    z = groups.values
    fig = go.Figure(go.Heatmap(z=z, x=list(groups.columns), y=list(groups.index), text=[[f"{v:.1f}" for v in r] for r in z],
                               texttemplate="%{text}", textfont=dict(color="#FFFFFF", size=14),
                               colorscale=[[0, "#1D5A63"], [0.5, "#B8761F"], [1, "#D4472E"]],
                               colorbar=dict(title="Error %", outlinewidth=0), xgap=3, ygap=3,
                               hovertemplate="%{y}, %{x}: %{z:.1f}% error<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="Sales volume group (lowest to highest)")
    show(style(fig, 420))
    st.markdown('<p class="note">Slow sellers are hardest for every model; LightGBM is lowest in most groups. The groups are '
                'volume tiers (items ranked by 2019 to 2021 sales), not product categories, because the dataset has no '
                'category column. Based on 10 series, so 2 items per group.</p>', unsafe_allow_html=True)

with tab_about:
    st.markdown("""
**How it works.** Naive and seasonal-naive baselines, SARIMA, Prophet and a global LightGBM model with lag, rolling and
calendar features. Validation is walk-forward only, with no random split. Every sales-based feature is at least as old
as the forecast horizon, so no future information is used. The order quantity is the sum of daily 90th-percentile
forecasts over your lead time and cover period, minus stock on hand.

**What to keep in mind**
- The dataset only has IDs (store_1, item_1). The store and item names shown here are demo labels added for readability.
- The data looks synthetic, and Ramadan and Eid features had no measurable effect.
- Only 100 of 2,500 store-item series (stores 1 to 10 by items 1 to 10) are modelled.
- SARIMA and Prophet were tested on 10 series because they are slow.
- Forecasts assume no promotion and the last known price. A real promo plan will change demand.
- Holiday dates are approximate, give or take a day.
- The order rule ignores holding cost, stockout cost and minimum order sizes.
""")