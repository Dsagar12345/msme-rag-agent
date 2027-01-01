# tests/test_figures.py
"""Tests for the reports the agent reads. Their sums are checked against the same sums done in pandas."""
import re
from contextlib import closing

import pandas as pd
import pytest

from src.agent import figures
from src.agent.check import wants_something
from src.agent.figures import REPORTS, CannotLookUp, calculate, read_bank_entries, read_health, read_report
from src.dashboard.formatting import rupees
from src.database import db


@pytest.fixture(scope="module")
def bank(sample_db):
    with closing(db.connect(sample_db)) as connection:
        rows = [dict(row) for row in connection.execute("SELECT * FROM bank_transactions WHERE business_id = 'BIZ003'")]
    return pd.DataFrame(rows).assign(month=lambda table: table["txn_date"].str[:7])


@pytest.fixture(scope="module")
def returns(sample_db):
    table = pd.DataFrame(db.get_gst_returns("BIZ003", db_path=sample_db))
    return table.assign(month=table["period_start"].str[:7]).set_index("month", drop=False)


def report(name, sample_db, *months):
    return read_report("BIZ003", name, *months, db_path=sample_db)


# ── Every report ───────────────────────────────────────────────────
def test_there_is_a_report_for_every_query_but_the_one_about_other_businesses():
    files = {path.stem for path in (db.SQL_DIR / "queries").glob("*.sql")}
    assert files - set(REPORTS) == {"business_comparison", "bank_entries", "months_covered"}


@pytest.mark.parametrize("name", REPORTS)
def test_every_report_has_a_table_and_a_period(name, sample_db):
    source = report(name, sample_db)
    assert source["metadata"]["title"] == REPORTS[name].title
    assert source["metadata"]["period"] == "January to December 2023"
    assert source["text"].startswith("| ")
    assert "nan" not in source["text"].lower() and "None" not in source["text"]


def test_sales(returns, sample_db):
    text = report("monthly_sales", sample_db)["text"]
    year = returns.loc["2023-01":, "taxable_value"]
    assert f"Total: sales {rupees(year.sum())}." in text
    assert f"Average for a month: {rupees(year.mean())} sales." in text
    assert f"Highest: March 2023, {rupees(year.max())}." in text and year.idxmax() == "2023-03"
    change = 100 * (year["2023-01"] / returns.loc["2022-12", "taxable_value"] - 1)
    assert f"| January 2023 | {rupees(year['2023-01'])} | {change:.1f}% |" in text  # Against a month that isn't shown


def test_gst(returns, sample_db):
    text = report("gst_settlement", sample_db, "2022-04", "2023-03")["text"]
    year = returns.loc["2022-04":"2023-03"]
    assert (f"Total: GST on sales {rupees(year['total_tax_collected'].sum())}, paid with tax credit "
            f"{rupees(year['itc_utilized'].sum())}, paid in cash {rupees(year['net_gst_payable'].sum())}.") in text


def test_unused_credit_counts_every_month_so_far(returns, sample_db):
    unused = (returns["itc_available"] - returns["itc_utilized"]).sum()
    assert f"Unused so far, with all the months before: {rupees(unused)}." in report("unused_credit", sample_db)["text"]


def test_the_short_months_are_named_in_order(sample_db):
    """A small model once read them out of the table, and called two of them fine"""
    flow = db.run_query("cash_flow", "BIZ003", sample_db)
    short = [figures.month_name(month) for month in flow.loc[flow["money_left"] < 0, "month_start"]]
    assert f"{len(short)} months ran short: {', '.join(short)}." in report("cash_shortfalls", sample_db)["text"]


def test_each_change_says_from_what(sample_db):
    assert "| Change from the month before |" in report("monthly_sales", sample_db)["text"]
    assert "| Change from a year earlier |" in report("year_on_year", sample_db)["text"]


def test_late_returns(sample_db):
    assert "3 of 12 returns were late. The longest delay was 5 days." in report("filing_record", sample_db)["text"]
    assert "1 of 1 returns was late." in report("filing_record", sample_db, "2023-12")["text"]
    assert report("filing_record", sample_db, "2023-10", "2023-11")["text"].endswith("0 of 2 returns were late.")


def test_spending_in_a_period(bank, sample_db):
    quarter = bank[(bank["txn_type"] == "DEBIT") & bank["month"].between("2023-10", "2023-12")]
    text = report("spending_by_category", sample_db, "2023-10", "2023-12")["text"]
    for category, spent in quarter.groupby("category")["amount"].sum().items():
        assert f"| {category} | {rupees(spent)} |" in text
    assert f"Total: spent {rupees(quarter['amount'].sum())}." in text


def test_a_total_for_three_months_says_so(sample_db):
    """A small model once gave it as the salary of one month"""
    for_all = "These are the totals for all the months from October to December 2023 together, and not for one month."
    assert for_all in report("spending_by_category", sample_db, "2023-10", "2023-12")["text"]
    assert "together" not in report("spending_by_category", sample_db, "2023-12")["text"]


def test_money_left_over(bank, sample_db):
    signed = bank["amount"].where(bank["txn_type"] == "CREDIT", -bank["amount"])
    text = report("cash_flow", sample_db)["text"]
    assert f"left over {rupees(signed.sum())}." in text and "not the profit" in text


def test_no_month_ran_short(sample_db):
    table = db.run_query("cash_flow", "BIZ003", sample_db)
    fine = table.loc[table["money_left"] > 0, "month_start"].iloc[0][:7]
    assert report("cash_shortfalls", sample_db, fine, fine)["text"] == "No month ran short of cash."


# ── Periods ────────────────────────────────────────────────────────
@pytest.mark.parametrize("asked, period", [
    (("", ""), "January to December 2023"),
    (("2023-10", ""), "October to December 2023"),
    (("", "2022-06"), "January to June 2022"),             # There is nothing before January 2022
    (("2022-11", "2023-01"), "November 2022 to January 2023"),
    (("2023-12", "2023-12"), "December 2023"),
    (("2023-11", "2024-06"), "November to December 2023"),  # Nor after December 2023
])
def test_the_source_names_the_months_it_really_covers(asked, period, sample_db):
    assert report("monthly_sales", sample_db, *asked)["metadata"]["period"] == period


def test_a_comparison_needs_a_year_before_it(sample_db):
    """It once called three months April 2022 to March 2023, and the model took their total for a whole year's sales"""
    assert report("year_on_year", sample_db, "2022-04", "2023-03")["metadata"]["period"] == "January to March 2023"
    with pytest.raises(CannotLookUp, match="They cover 2023-01 to 2023-12"):
        report("year_on_year", sample_db, "2022-04", "2022-12")


@pytest.mark.parametrize("name", REPORTS)
def test_every_month_of_the_period_is_in_the_table(name, sample_db):
    table = report(name, sample_db, "2022-01", "2023-12")["table"]
    column = next((column for column in table.columns if column in ("period_start", "month_start")), None)
    if column and name != "cash_shortfalls":  # That one only lists the bad months
        first, last = (pd.Period(month[:7], "M") for month in (table[column].iloc[0], table[column].iloc[-1]))
        assert report(name, sample_db, "2022-01", "2023-12")["metadata"]["period"] == figures.period_name(str(first), str(last))
        assert len(table) == (last - first).n + 1


@pytest.mark.parametrize("asked, problem", [
    (("2024-01", "2024-03"), "no figures for that period. They cover 2022-01 to 2023-12"),
    (("2023-06", "2023-01"), "no figures for that period"),
    (("December 2023", ""), "Write months like 2023-12"),
    (("2023-13", ""), "isn't a month"),
])
def test_months_that_do_not_work(asked, problem, sample_db):
    with pytest.raises(CannotLookUp, match=re.escape(problem)):
        report("monthly_sales", sample_db, *asked)


# ── Bank entries ───────────────────────────────────────────────────
def test_the_balance_is_in_the_first_row(bank, sample_db):
    text = read_bank_entries("BIZ003", db_path=sample_db)["text"]
    last = bank.sort_values(["txn_date", "transaction_id"]).iloc[-1]
    assert text.split("\n")[2].endswith(f"{rupees(last['balance'])} |")
    assert f"{len(bank)} entries match" in text and "Only the 10 latest are listed." in text


def test_the_largest_payment(bank, sample_db):
    source = read_bank_entries("BIZ003", "in", order="largest", db_path=sample_db)
    assert source["table"]["money_in"].iloc[0] == bank.loc[bank["txn_type"] == "CREDIT", "amount"].max()
    assert source["table"]["money_out"].isna().all()


def test_one_category(bank, sample_db):
    rent = bank[bank["category"] == "Rent"]
    text = read_bank_entries("BIZ003", category="rent", db_path=sample_db)["text"]
    assert f"12 entries match: ₹0 in and {rupees(rent['amount'].sum())} out in total." in text


def test_a_category_that_does_not_exist(sample_db):
    with pytest.raises(CannotLookUp, match="The categories are: GST Payment, Loan EMI, Marketing"):
        read_bank_entries("BIZ003", category="Salaries", db_path=sample_db)


def test_a_business_without_figures(tmp_path):
    path = tmp_path / "empty.db"
    db.build_database([{"business_id": "BIZ001", "name": "New Traders", "industry": "Textile", "gstin": "07AABCS1429B1ZP",
                        "state": "Delhi", "registration_year": 2026, "business_size": "Micro", "monthly_revenue_base": 1,
                        "gst_registered": True, "created_at": "2026-01-01"}], [], [], path)
    assert figures.months_covered("BIZ001", path) == {}
    for look_up in (lambda: read_report("BIZ001", "cash_flow", db_path=path), lambda: read_health("BIZ001", path),
                    lambda: read_bank_entries("BIZ001", db_path=path)):
        with pytest.raises(CannotLookUp):
            look_up()


def test_financial_health(sample_db):
    text = read_health("BIZ003", sample_db)["text"]
    assert text.startswith("Financial health: 79.6 out of 100, good.")
    assert "GST compliance: 87.5 out of 100." in text and "Rs " not in text


def test_no_note_in_the_sample_data_looks_like_a_scam(sample_db):
    for business in ("BIZ001", "BIZ002", "BIZ003"):
        entries = db.run_query("bank_entries", business, sample_db, txn_type="", category="", largest_first=False)
        assert not [note for note in entries["description"] if wants_something(note)]


# ── Calculator ─────────────────────────────────────────────────────
@pytest.mark.parametrize("calculation, result", [
    ("20% * 55,36,033", "= 1,107,206.60, or ₹11,07,207"),
    ("(834208 - 522114) / 522114 * 100", "= 59.78,"),
    ("₹1.5 lakh x 18%", "= 27,000.00,"),
    ("-3 + 2 * 4", "= 5.00,"),
])
def test_calculate(calculation, result):
    assert result in calculate(calculation)["text"]


@pytest.mark.parametrize("calculation", [
    "2 ** 9999999", "1 / 0", "", "sales / 12", "__import__('os').getcwd()", "(lambda: 1)()", "1 if 1 else 2", "[1, 2]",
    "True + 1", "'a' * 9", "(" * 180, "9" * 199 + "*9.0e300", "1 + 1 # call 98765 43210",
])
def test_the_calculator_only_calculates(calculation):
    with pytest.raises(CannotLookUp):
        calculate(calculation)
