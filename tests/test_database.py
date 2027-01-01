# tests/test_database.py
"""Tests for the SQL database: the sample data, the rules in schema.sql, and every query.

The queries are checked against the same sums done separately in pandas.
"""
import pandas as pd
import pytest

from src.data_pipeline.generate_synthetic_data import generate_all_data
from src.database import db

# The copy of SQLite that db.py uses, which isn't always the one Python came with (see vector_store.py)
sqlite3 = db.sqlite3


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    """A freshly generated copy of the sample database."""
    path = tmp_path_factory.mktemp("database") / "msme.db"
    generate_all_data(path)
    return path


@pytest.fixture(scope="module")
def returns(db_path):
    return pd.DataFrame(db.get_gst_returns("BIZ002", db_path=db_path))


@pytest.fixture(scope="module")
def bank(db_path):
    connection = db.connect(db_path)
    rows = [dict(row) for row in connection.execute(
        "SELECT * FROM bank_transactions WHERE business_id = 'BIZ002'")]
    connection.close()
    return pd.DataFrame(rows).assign(month=lambda table: table["txn_date"].str[:7])


def query(name, db_path):
    return db.run_query(name, "BIZ002", db_path)


# ── Sample data ────────────────────────────────────────────────────
def test_sample_data_is_complete(db_path):
    businesses = db.list_businesses(db_path)
    assert [b["business_id"] for b in businesses] == ["BIZ001", "BIZ002", "BIZ003"]
    assert all(len(db.get_gst_returns(b["business_id"], db_path=db_path)) == 24 for b in businesses)


def test_sample_data_is_the_same_every_time(db_path, tmp_path, returns):
    generate_all_data(tmp_path / "again.db")
    again = pd.DataFrame(db.get_gst_returns("BIZ002", db_path=tmp_path / "again.db"))
    pd.testing.assert_frame_equal(again, returns)


def test_gst_adds_up(returns):
    """Tax on sales is settled with credit and cash, and never with more credit than the tax."""
    settled = returns["itc_utilized"] + returns["net_gst_payable"]
    assert (settled - returns["total_tax_collected"]).abs().max() < 0.03
    assert (returns["itc_utilized"] <= returns["total_tax_collected"]).all()
    assert (returns["net_gst_payable"] > 0).all()


# ── Reading ────────────────────────────────────────────────────────
def test_returns_come_oldest_first(returns):
    assert returns["period_start"].is_monotonic_increasing
    assert returns["return_period"].iloc[0] == "01-2022"


def test_last_returns_are_the_most_recent(db_path):
    latest = db.get_gst_returns("BIZ001", last=6, db_path=db_path)
    assert [r["return_period"] for r in latest] == [
        "07-2023", "08-2023", "09-2023", "10-2023", "11-2023", "12-2023"]


def test_lateness_is_worked_out_from_the_dates(returns):
    days = (pd.to_datetime(returns["filing_date"]) - pd.to_datetime(returns["due_date"])).dt.days
    assert returns["late_filing_days"].tolist() == days.tolist()
    assert returns["filed_on_time"].tolist() == (days == 0).tolist()
    assert (days > 0).sum() == 4


def test_unknown_business(db_path):
    assert db.get_business("BIZ999", db_path) is None
    assert db.get_gst_returns("BIZ999", db_path=db_path) == []


def test_missing_database_says_how_to_build_it(tmp_path):
    with pytest.raises(db.DatabaseNotBuilt, match="generate_synthetic_data.py"):
        db.list_businesses(tmp_path / "missing.db")


def test_old_sample_data_is_noticed(tmp_path):
    path = tmp_path / "msme.db"
    generate_all_data(path)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 1")
    connection.close()
    with pytest.raises(db.DatabaseNotBuilt, match="older version of this project. Run: python src/data_pipeline"):
        db.list_businesses(path)


def test_readers_cannot_change_the_data(db_path):
    connection = db.connect(db_path)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM gst_returns")
    connection.close()


# ── Rules in schema.sql ────────────────────────────────────────────
BUSINESS = {
    "business_id": "BIZ001", "name": "Test Traders", "industry": "Textile", "gstin": "07AABCS1429B1ZP",
    "state": "Delhi", "registration_year": 2018, "business_size": "Micro",
    "monthly_revenue_base": 100000, "gst_registered": True, "created_at": "2026-01-01",
}
RETURN = {
    "business_id": "BIZ001", "period_start": "2025-01-01", "taxable_value": 100000,
    "cgst_collected": 9000, "sgst_collected": 9000, "igst_collected": 0,
    "itc_available": 12000, "itc_utilized": 10000, "net_gst_payable": 8000,
    "due_date": "2025-02-20", "filing_date": "2025-02-20",
}


def test_a_valid_return_is_accepted(tmp_path):
    db.build_database([BUSINESS], [RETURN], [], tmp_path / "test.db")
    assert len(db.get_gst_returns("BIZ001", db_path=tmp_path / "test.db")) == 1


@pytest.mark.parametrize("problem, returns", [
    ("more credit used than the tax due", [{**RETURN, "itc_available": 30000, "itc_utilized": 20000}]),
    ("more credit used than available", [{**RETURN, "itc_available": 5000}]),
    ("negative sales", [{**RETURN, "taxable_value": -1}]),
    ("two returns for one month", [RETURN, RETURN]),
    ("a business that doesn't exist", [{**RETURN, "business_id": "BIZ999"}]),
])
def test_impossible_returns_are_rejected(tmp_path, problem, returns):
    with pytest.raises(sqlite3.IntegrityError):
        db.build_database([BUSINESS], returns, [], tmp_path / "test.db")


def test_a_failed_build_keeps_the_old_database(tmp_path):
    path = tmp_path / "test.db"
    db.build_database([BUSINESS], [RETURN], [], path)
    with pytest.raises(sqlite3.IntegrityError):
        db.build_database([BUSINESS], [RETURN, RETURN], [], path)
    assert len(db.get_gst_returns("BIZ001", db_path=path)) == 1
    assert [file.name for file in tmp_path.iterdir()] == ["test.db"]


# ── Queries, checked against pandas ────────────────────────────────
def test_monthly_sales(db_path, returns):
    result = query("monthly_sales", db_path)
    sales = returns["taxable_value"]
    assert result["sales"].tolist() == sales.tolist()
    pd.testing.assert_series_equal(result["change_pct"], (sales.pct_change() * 100).round(1), check_names=False)
    pd.testing.assert_series_equal(
        result["three_month_average"], sales.rolling(3).mean(), check_names=False, atol=0.01)


def test_gst_settlement(db_path, returns):
    result = query("gst_settlement", db_path)
    assert result["paid_with_credit"].tolist() == returns["itc_utilized"].tolist()
    assert result["paid_in_cash"].tolist() == returns["net_gst_payable"].tolist()


def test_filing_record(db_path, returns):
    assert query("filing_record", db_path)["days_late"].tolist() == returns["late_filing_days"].tolist()


def test_cash_flow(db_path, bank):
    result = query("cash_flow", db_path).set_index("month_start")
    totals = bank.pivot_table(index="month", columns="txn_type", values="amount", aggfunc="sum", fill_value=0)
    assert result.index.str[:7].tolist() == totals.index.tolist()
    assert result["money_in"].tolist() == pytest.approx(totals["CREDIT"].tolist(), abs=0.01)
    assert result["money_out"].tolist() == pytest.approx(totals["DEBIT"].tolist(), abs=0.01)


def test_spending_by_category(db_path, bank):
    result = query("spending_by_category", db_path).set_index("category")
    totals = bank[bank["txn_type"] == "DEBIT"].groupby("category")["amount"].sum()
    assert result["spent"].to_dict() == pytest.approx(totals.to_dict(), abs=0.01)
    assert result["spent"].is_monotonic_decreasing
    assert result["share_pct"].sum() == pytest.approx(100, abs=0.5)


def test_year_on_year(db_path, returns):
    result = query("year_on_year", db_path)
    sales = returns.set_index("period_start")["taxable_value"]
    assert len(result) == 12
    for row in result.itertuples():
        a_year_earlier = f"{int(row.period_start[:4]) - 1}{row.period_start[4:]}"
        assert (row.sales, row.sales_a_year_earlier) == (sales[row.period_start], sales[a_year_earlier])


def test_unused_credit(db_path, returns):
    unused = returns["itc_available"] - returns["itc_utilized"]
    result = query("unused_credit", db_path)
    assert result["unused_so_far"].tolist() == pytest.approx(unused.cumsum().tolist(), abs=0.02)


def test_cash_shortfalls(db_path):
    months = query("cash_flow", db_path)
    short = months[months["money_out"] > months["money_in"]]
    result = query("cash_shortfalls", db_path)
    assert set(result["month_start"]) == set(short["month_start"])
    assert result["shortfall"].is_monotonic_decreasing


def test_business_comparison(db_path):
    result = query("business_comparison", db_path).set_index("business_name")
    assert result["on_time"].to_dict() == {
        "Sharma Textile Traders": 23, "Kumar Foods Pvt Ltd": 21, "Patel Electronics": 20}
    assert result["filing_rank"].to_dict() == {
        "Sharma Textile Traders": 1, "Kumar Foods Pvt Ltd": 2, "Patel Electronics": 3}
