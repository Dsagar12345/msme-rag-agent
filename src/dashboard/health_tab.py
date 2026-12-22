# src/dashboard/health_tab.py
"""The Financial health tab: a score out of 100, alerts, and charts from the SQL database."""
from datetime import date
from html import escape

import streamlit as st

from src.dashboard import charts
from src.dashboard.formatting import readable, rupees, with_rupee_signs
from src.database import db
from src.financial_intelligence.alert_system import ProactiveAlertSystem, today_in_india
from src.financial_intelligence.health_scorer import FinancialHealthScorer

ALERT_LABELS = {
    "CRITICAL": ":red[:material/error: **Critical**]",
    "WARNING": ":orange[:material/warning: **Warning**]",
    "INFO": ":blue[:material/event: **Coming up**]",
    "POSITIVE": ":green[:material/check_circle: **Good news**]",
}


@st.cache_data
def assess(business_id: str, today: date) -> tuple[dict, list]:
    """The score and alerts for one business. Some alerts count days, so they are redone daily."""
    business = db.get_business(business_id)
    returns = db.get_gst_returns(business_id)
    report = FinancialHealthScorer().calculate_overall_score(business_id, returns)
    alerts = ProactiveAlertSystem(today).generate_all_alerts(business_id, returns, business)
    return report, alerts


@st.cache_data
def query(name: str, business_id: str):
    return db.run_query(name, business_id)


def explain_scores(scores: dict, filings) -> list[tuple]:
    """Name, score and a plain-language reason for each of the five parts."""
    gst, stability = scores["gst_compliance"], scores["revenue_stability"]
    liquidity, growth, tax = scores["liquidity"], scores["growth"], scores["tax_efficiency"]

    on_time = int((filings["days_late"] == 0).sum())
    longest = int(filings["days_late"].max())
    drops = stability["severe_drops"]
    change = growth["period_growth_pct"]
    direction = "up" if change >= 0 else "down"

    return [
        ("GST filing", gst["score"],
         f"{on_time} of {len(filings)} returns filed on time."
         + (f" The longest delay was {longest} days." if longest else "")),
        ("Steady sales", stability["score"],
         f"{stability['stability']}. Sales fell by more than 30% in "
         f"{drops} {'month' if drops == 1 else 'months'}."),
        ("Cash left after GST", liquidity["score"],
         f"GST paid in cash took {liquidity['tax_burden_pct']}% of sales over the last three months."),
        ("Sales growth", growth["score"],
         f"The last 12 months were {direction} {abs(change)}% on the 12 before."),
        ("Use of tax credit", tax["score"],
         f"{tax['itc_utilization_rate']}% used. {rupees(tax['unclaimed_itc'])} is still unclaimed."),
    ]


def show_scores(report: dict, filings):
    summary, parts = st.columns([1, 3], gap="large")
    with summary:
        st.html(
            f"""<p class="overall"><span class="overall-score">{report['overall_score']:.0f}</span>
                <span class="overall-outof">out of 100</span></p>
                <p class="overall-rating">{escape(report['rating'].capitalize())}</p>
                <p class="overall-note">Worked out from GST returns with fixed rules. No AI is involved.</p>"""
        )
    with parts:
        rows = ""
        for name, score, reason in explain_scores(report["scores"], filings):
            rows += f"""
                <div class="score{' at-risk' if score < 50 else ''}">
                    <span class="score-name">{escape(name)}</span>
                    <span class="score-track" role="meter" aria-label="{escape(name)}"
                          aria-valuemin="0" aria-valuemax="100" aria-valuenow="{score:.0f}">
                        <span class="score-fill" style="width: {score:.0f}%"></span></span>
                    <span class="score-value">{score:.0f}</span>
                    <p class="score-reason">{escape(reason)}</p>
                </div>"""
        st.html(f'<div class="scores">{rows}</div>')


def show_alerts(alerts: list):
    st.subheader("Alerts", anchor=False)
    if not alerts:
        st.markdown("Nothing needs attention right now.")
    with st.container(key="alerts"):
        for alert in alerts:
            # "~" would turn into strikethrough in Markdown
            title, message, action = (
                with_rupee_signs(alert[key]).replace("~", "about ") for key in ("title", "message", "action")
            )
            kind, details = st.columns([1, 3], gap="large")
            kind.markdown(ALERT_LABELS[alert["type"]])
            details.markdown(f"**{title}**  \n{message} {action}")


def show_chart(title: str, description: str, draw, query_name: str, business_id: str, alt: str):
    """A chart with its title, and a button that opens the numbers and the SQL behind it."""
    table = query(query_name, business_id)
    heading = st.container(horizontal=True, wrap=False)
    heading.markdown(f"**{title}**  \n:gray[{description}]", width="stretch")
    with heading.popover("SQL", icon=":material/table:", type="tertiary"):
        st.dataframe(readable(table), hide_index=True, height=260)
        st.code(db.load_query(query_name).strip(), language="sql", wrap_lines=True)
    st.altair_chart(draw(table), width="stretch", theme=None, alt=alt)


def render(business: dict):
    business_id = business["business_id"]
    report, alerts = assess(business_id, today_in_india())

    show_scores(report, query("filing_record", business_id))
    st.space("small")
    show_alerts(alerts)
    st.space("small")

    st.subheader("Sales, tax and cash", anchor=False)
    left, right = st.columns(2, gap="large")
    with left:
        show_chart("Sales by month", "The line is the three-month average.",
                   charts.sales, "monthly_sales", business_id,
                   alt="Bar chart of monthly sales with a three-month average line")
    with right:
        show_chart("GST on each month's sales", "Tax credit covers part of it. The rest is paid in cash.",
                   charts.gst_settlement, "gst_settlement", business_id,
                   alt="Stacked bar chart of GST paid in cash and covered by tax credit, by month")

    left, right = st.columns(2, gap="large")
    with left:
        show_chart("Money in and out", "From the bank statement.",
                   charts.cash_flow, "cash_flow", business_id,
                   alt="Bar chart of money coming in and going out of the bank account, by month")
        show_chart("GST returns filed late", "One square for each monthly return.",
                   charts.filing_calendar, "filing_record", business_id,
                   alt="Calendar grid of GST returns, showing which were filed late and by how many days")
    with right:
        show_chart("Where the money went", "Total spending by category, from the bank statement.",
                   charts.spending, "spending_by_category", business_id,
                   alt="Horizontal bar chart of total spending by category, largest first")
