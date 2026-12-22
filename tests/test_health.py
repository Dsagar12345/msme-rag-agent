# tests/test_health.py
"""Tests for the health score and alerts."""
from datetime import date

import pytest

from src.financial_intelligence.alert_system import ProactiveAlertSystem
from src.financial_intelligence.health_scorer import FinancialHealthScorer

# Sales through a year: slow in January and February, busy in October and November
SEASON = [80, 82, 120, 100, 100, 100, 100, 100, 100, 135, 135, 100]


def make_returns(sales: list, credit_share: float = 0.6) -> list:
    """GST returns at 18% tax, with credit covering part of it."""
    returns = []
    for amount in sales:
        tax = amount * 1000 * 0.18
        returns.append({
            "taxable_value": amount * 1000, "total_tax_collected": tax,
            "itc_available": tax * credit_share, "itc_utilized": tax * credit_share,
            "net_gst_payable": tax * (1 - credit_share), "filed_on_time": True, "late_filing_days": 0,
        })
    return returns


def alert_titles(returns: list, word: str, today: date = date(2026, 12, 22)) -> list:
    """The titles of the alerts that have a word in them."""
    alerts = ProactiveAlertSystem(today).generate_all_alerts("BIZ001", returns, {})
    return [alert["title"] for alert in alerts if word in alert["title"]]


def test_festival_season_is_not_growth():
    """Two identical years end higher than they start, but nothing has grown."""
    returns = make_returns(SEASON * 2)
    growth = FinancialHealthScorer().score_growth(returns)
    assert growth["period_growth_pct"] == 0
    assert growth["trend"] == "Flat"
    assert alert_titles(returns, "Revenue") == []


def test_real_growth_is_reported():
    returns = make_returns(SEASON + [month * 1.4 for month in SEASON])
    growth = FinancialHealthScorer().score_growth(returns)
    assert growth["period_growth_pct"] == 40
    assert growth["trend"] == "Moderate Growth"
    assert alert_titles(returns, "Revenue") == ["Strong Revenue Growth of 40%"]


def test_growth_falls_back_to_the_trend_with_under_two_years():
    growth = FinancialHealthScorer().score_growth(make_returns([100, 110, 120, 130, 140, 150]))
    assert growth["trend"] == "Strong Growth"


@pytest.mark.parametrize("credit_share, score", [
    (0.6, 80),  # 7.2% of sales paid as GST scores 70, plus 10 because credit covers over half the tax
    (0.2, 55),  # 14.4% of sales, and too little credit for a bonus
])
def test_liquidity_measures_credit_against_the_tax(credit_share, score):
    assert FinancialHealthScorer().score_liquidity(make_returns([100] * 3, credit_share))["score"] == score


# ── Alerts ─────────────────────────────────────────────────────────
def test_the_end_of_the_festival_season_is_not_a_drop():
    """Sales fall by a quarter from November to December every year."""
    assert alert_titles(make_returns(SEASON * 2), "Revenue Down") == []


def test_a_real_drop_is_reported():
    returns = make_returns(SEASON + SEASON[:-1] + [60])
    assert alert_titles(returns, "Revenue Down") == ["Revenue Down 40% on the Same Month Last Year"]
    assert alert_titles(make_returns([100, 100, 80]), "Revenue Down") == ["Revenue Down 20% on the Month Before"]


@pytest.mark.parametrize("today, titles", [
    (date(2026, 12, 10), ["Advance Tax Due in 5 Days"]),
    (date(2026, 12, 15), ["Advance Tax Due Today"]),
    (date(2026, 12, 16), []),
    (date(2026, 11, 10), []),
])
def test_advance_tax_reminder(today, titles):
    assert alert_titles(make_returns([100] * 6), "Advance Tax", today) == titles


@pytest.mark.parametrize("today, due", [
    (date(2026, 12, 19), "Due Tomorrow"),
    (date(2026, 12, 20), "Due Today"),
    (date(2026, 12, 22), "Due in 29 Days"),  # 20 January
    (date(2027, 1, 31), "Due in 20 Days"),   # 20 February
    (date(2027, 2, 21), "Due in 27 Days"),   # 20 March
])
def test_gst_payment_counts_to_the_real_date(today, due):
    [title] = alert_titles(make_returns([500] * 6), "GST Payment", today)
    assert title.endswith(due)


@pytest.mark.parametrize("monthly_sales, category", [(50, "Shishu"), (300, "Kishore"), (500, "Tarun")])
def test_mudra_category_follows_sales(monthly_sales, category):
    [title] = alert_titles(make_returns([monthly_sales] * 6), "MUDRA")
    assert category in title


def test_composition_limit_is_1_5_crore():
    assert alert_titles(make_returns([160] * 12), "Composition") == []  # Rs 19.2 lakh a year
    assert len(alert_titles(make_returns([1200] * 12), "Composition")) == 1  # Rs 1.44 crore
    assert alert_titles(make_returns([1300] * 12), "Composition") == []  # Already over


def test_late_filing_alert_averages_only_the_late_returns():
    returns = make_returns([100] * 6)
    for record, days in zip(returns[-2:], (10, 30)):
        record.update(filed_on_time=False, late_filing_days=days)
    alerts = ProactiveAlertSystem().generate_all_alerts("BIZ001", returns, {})
    assert alerts[0]["title"] == "Repeated Late GST Filings Detected"
    assert "2 of your last 3 GST returns were filed late (average 20 days delay)" in alerts[0]["message"]
