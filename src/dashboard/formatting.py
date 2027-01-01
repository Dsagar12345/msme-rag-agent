# src/dashboard/formatting.py
"""Writes money and months the way Indian readers expect: Rs 103696 becomes ₹1,03,696."""
import re
import string

import pandas as pd


def rupees(amount) -> str:
    """₹1,03,696: a comma after the first three digits from the right, then after every two."""
    if pd.isna(amount):
        return ""
    digits = f"{abs(round(amount)):d}"
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    sign = "-" if round(amount) < 0 else ""
    return f"{sign}₹{','.join(groups + [tail])}"


def short_rupees(amount) -> str:
    """₹85,000, ₹4.5 lakh or ₹1.1 crore."""
    if abs(amount) >= 10_000_000:
        return f"₹{amount / 10_000_000:.1f} crore"
    if abs(amount) >= 100_000:
        return f"₹{amount / 100_000:.1f} lakh"
    return rupees(amount)


def with_rupee_signs(text: str) -> str:
    """Rewrites amounts such as "Rs 103,696" inside a sentence as "₹1,03,696"."""
    return re.sub(r"Rs (\d+(?:,\d+)*)", lambda match: rupees(int(match.group(1).replace(",", ""))), text)


def ordinal(number: int) -> str:
    """1st, 2nd, 3rd, 4th, 11th, 21st"""
    ending = "th" if number % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{ending}"


def month_label(value) -> str:
    return pd.to_datetime(value).strftime("%b %Y")


MONEY_COLUMNS = {
    "sales", "three_month_average", "gst_on_sales", "paid_with_credit", "paid_in_cash",
    "money_in", "money_out", "money_left", "shortfall", "balance", "spent", "total_sales", "gst_paid_in_cash",
    "unused_credit", "sales_a_year_earlier", "credit_available", "credit_used", "unused",
    "unused_so_far",
}
MONTH_COLUMNS = {"period_start", "month_start"}


def readable(table: pd.DataFrame):
    """Formats a query result for display. The columns keep their SQL names, and still sort as numbers."""
    formats = {}
    for column in table.columns:
        if column in MONEY_COLUMNS:
            formats[column] = rupees
        elif column in MONTH_COLUMNS:
            formats[column] = month_label
        elif column.endswith("_pct"):
            formats[column] = lambda value: "" if pd.isna(value) else f"{value:.1f}%"
    return table.style.format(formats)


def plain(text: str) -> str:
    """Text to show exactly as it was typed, in a place where Streamlit expects Markdown."""
    return re.sub(rf"([{re.escape(string.punctuation)}])", r"\\\1", text)
