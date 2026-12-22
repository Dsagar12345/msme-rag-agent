# src/dashboard/charts.py
"""The charts on the Financial health tab. Each takes the result of one SQL query."""
import altair as alt
import pandas as pd

from src.dashboard.formatting import month_label, rupees, short_rupees
from src.dashboard.style import colours

FONT = "Hind, sans-serif"

# ₹4 L means 4 lakh. Vega can't group digits the Indian way, so axis labels are built here.
MONEY_AXIS = (
    "datum.value == 0 ? '0' : "
    "datum.value >= 100000 ? '₹' + format(datum.value / 100000, '.1~f') + ' L' : "
    "'₹' + format(datum.value / 1000, '.0f') + 'K'"
)


def _finish(chart, height: int):
    """Applies the shared look: hairline grid, quiet axes, no frame."""
    c = colours()
    return (
        chart.properties(height=height, background="transparent")
        .configure(font=FONT)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=c["muted"], labelFontSize=12, gridColor=c["rule"],
                        domainColor=c["neutral"], tickColor=c["neutral"], title=None)
        .configure_legend(orient="top", direction="horizontal", title=None, labelColor=c["ink"],
                          labelFontSize=13, symbolType="square", symbolSize=110, offset=8,
                          columnPadding=18)
    )


def _month_axis(every: int):
    """A month axis that labels one month in every few, so labels fit on a phone."""
    return alt.Axis(
        labelAngle=0, ticks=False, labelPadding=8,
        labelExpr=f"month(datum.value) % {every} == 0 ? timeFormat(datum.value, '%b %y') : ''",
    )


def sales(table: pd.DataFrame):
    c = colours()
    data = table.assign(
        month=pd.to_datetime(table["period_start"]),
        label=table["period_start"].map(month_label),
        sales_label=table["sales"].map(rupees),
        average_label=table["three_month_average"].map(rupees),
    )
    base = alt.Chart(data).encode(
        x=alt.X("yearmonth(month):O", axis=_month_axis(every=6)),
        tooltip=[alt.Tooltip("label", title="Month"),
                 alt.Tooltip("sales_label", title="Sales"),
                 alt.Tooltip("average_label", title="Three-month average")],
    )
    bars = base.mark_bar(color=c["indigo_mid"], size=11, cornerRadiusEnd=3).encode(
        y=alt.Y("sales:Q", axis=alt.Axis(labelExpr=MONEY_AXIS, tickCount=4, domain=False, ticks=False)),
    )
    average = base.transform_filter("isValid(datum.three_month_average)").mark_line(
        color=c["indigo"], strokeWidth=2.5, interpolate="monotone",
    ).encode(y="three_month_average:Q")
    return _finish(bars + average, height=230)


def gst_settlement(table: pd.DataFrame):
    c = colours()
    names = {"paid_in_cash": "Paid in cash", "paid_with_credit": "Covered by tax credit"}
    data = table.melt("period_start", list(names), var_name="part", value_name="amount")
    data = data.assign(
        month=pd.to_datetime(data["period_start"]),
        label=data["period_start"].map(month_label),
        part=data["part"].map(names),
        amount_label=data["amount"].map(rupees),
        order=data["part"].map({"paid_in_cash": 0, "paid_with_credit": 1}),
    )
    chart = alt.Chart(data).mark_bar(size=11, stroke=c["surface"], strokeWidth=1).encode(
        x=alt.X("yearmonth(month):O", axis=_month_axis(every=6)),
        y=alt.Y("amount:Q", axis=alt.Axis(labelExpr=MONEY_AXIS, tickCount=4, domain=False, ticks=False)),
        color=alt.Color("part:N", scale=alt.Scale(
            domain=list(names.values()), range=[c["orange"], c["neutral"]])),
        order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("label", title="Month"), alt.Tooltip("part", title="Part"),
                 alt.Tooltip("amount_label", title="Amount")],
    )
    return _finish(chart, height=230)


def filing_calendar(table: pd.DataFrame):
    """One square per return, a row for each year. Late returns show how many days late they were."""
    c = colours()
    month = pd.to_datetime(table["period_start"])
    data = table.assign(
        year=month.dt.year.astype(str),
        month=month.dt.strftime("%b"),
        label=table["period_start"].map(month_label),
        status=table["days_late"].map(lambda days: "Days late" if days else "On time"),
        days=table["days_late"].map(lambda days: str(days) if days else ""),
        detail=table["days_late"].map(lambda days: f"{days} days late" if days else "On time"),
    )
    base = alt.Chart(data).encode(
        x=alt.X("month:N", sort=None, axis=alt.Axis(
            labelAngle=0, ticks=False, domain=False, orient="top", labelPadding=6,
            labelExpr="slice(datum.label, 0, 1)")),
        y=alt.Y("year:N", axis=alt.Axis(ticks=False, domain=False, labelPadding=8)),
        tooltip=[alt.Tooltip("label", title="Return for"), alt.Tooltip("detail", title="Filed")],
    )
    squares = base.mark_rect(cornerRadius=3, stroke=c["surface"], strokeWidth=3).encode(
        color=alt.Color("status:N", scale=alt.Scale(
            domain=["On time", "Days late"], range=[c["indigo_soft"], c["critical"]])),
    )
    numbers = base.mark_text(fontSize=13, fontWeight=600, color=c["surface"]).encode(text="days:N")
    return _finish(squares + numbers, height=110)


def cash_flow(table: pd.DataFrame):
    c = colours()
    names = {"money_in": "Money in", "money_out": "Money out"}
    data = table.melt("month_start", list(names), var_name="direction", value_name="amount")
    data = data.assign(
        month=pd.to_datetime(data["month_start"]),
        label=data["month_start"].map(month_label),
        direction=data["direction"].map(names),
        amount_label=data["amount"].map(rupees),
    )
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("yearmonth(month):O", axis=_month_axis(every=3), scale=alt.Scale(paddingInner=0.3)),
        xOffset=alt.XOffset("direction:N", sort=list(names.values()), scale=alt.Scale(paddingInner=0.12)),
        y=alt.Y("amount:Q", axis=alt.Axis(labelExpr=MONEY_AXIS, tickCount=4, domain=False, ticks=False)),
        color=alt.Color("direction:N", scale=alt.Scale(
            domain=list(names.values()), range=[c["indigo"], c["orange"]])),
        tooltip=[alt.Tooltip("label", title="Month"), alt.Tooltip("direction", title="Direction"),
                 alt.Tooltip("amount_label", title="Amount")],
    )
    return _finish(chart, height=230)


def spending(table: pd.DataFrame):
    c = colours()
    data = table.assign(
        spent_label=table["spent"].map(rupees),
        short_label=table["spent"].map(short_rupees),
        share_label=table["share_pct"].map(lambda share: f"{share:.1f}% of spending"),
    )
    base = alt.Chart(data).encode(
        x=alt.X("spent:Q", axis=None, scale=alt.Scale(domainMax=float(table["spent"].max()) * 1.4)),
        y=alt.Y("category:N", sort=None, axis=alt.Axis(
            ticks=False, domain=False, labelColor=c["ink"], labelFontSize=13, labelPadding=8)),
        tooltip=[alt.Tooltip("category", title="Category"), alt.Tooltip("spent_label", title="Spent"),
                 alt.Tooltip("share_label", title="Share")],
    )
    bars = base.mark_bar(color=c["orange"], size=13, cornerRadiusEnd=3)
    labels = base.mark_text(align="left", dx=6, fontSize=12, color=c["muted"]).encode(text="short_label:N")
    return _finish(bars + labels, height=280)
