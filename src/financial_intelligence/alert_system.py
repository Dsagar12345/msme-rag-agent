# src/financial_intelligence/alert_system.py
import numpy as np
from datetime import date, datetime, timedelta, timezone
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Deadlines follow the date in India, wherever the server is. India has no daylight saving,
# so a fixed offset is enough.
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))

# How much of the year's income tax has to be paid by the 15th of these months
ADVANCE_TAX_DUE = {6: 15, 9: 45, 12: 75, 3: 100}


def today_in_india() -> date:
    return datetime.now(INDIA_TIME).date()


def when(days: int) -> str:
    return {0: "Today", 1: "Tomorrow"}.get(days, f"in {days} Days")


class ProactiveAlertSystem:
    """
    Generates proactive financial alerts WITHOUT being asked.
    Runs automatically and flags issues before they become problems.

    Alert Types:
    - CRITICAL  🔴 — Needs immediate action (penalties imminent)
    - WARNING   🟠 — Needs attention this week
    - INFO      🟡 — Good to know, plan ahead
    - POSITIVE  🟢 — Good news worth highlighting
    """

    def __init__(self, today: date = None):
        self.alerts = []
        self.today = today or today_in_india()

    def _add_alert(self, alert_type: str, category: str,
                   title: str, message: str, action: str,
                   business_id: str):
        icons = {
            "CRITICAL": "🔴",
            "WARNING": "🟠",
            "INFO": "🟡",
            "POSITIVE": "🟢"
        }
        self.alerts.append({
            "type": alert_type,
            "icon": icons.get(alert_type, "⚪"),
            "category": category,
            "title": title,
            "message": message,
            "action": action,
            "business_id": business_id,
            "generated_at": datetime.now(INDIA_TIME).isoformat()
        })

    # ── GST Alerts ─────────────────────────────────────────────────
    def check_gst_filing_alerts(self, gst_records: list, business_id: str):
        if not gst_records:
            return

        # Check late filing pattern
        recent = gst_records[-3:]
        late_days = [r.get("late_filing_days", 0) for r in recent if not r.get("filed_on_time", True)]
        late_count = len(late_days)

        if late_count >= 2:
            self._add_alert(
                "CRITICAL", "GST Compliance",
                "Repeated Late GST Filings Detected",
                f"{late_count} of your last 3 GST returns were filed late "
                f"(average {np.mean(late_days):.0f} days delay). "
                f"Each one attracts a late fee of Rs 50/day under Section 47, "
                f"and the pattern can trigger a GST audit.",
                "Set calendar reminders for the 20th of every month.",
                business_id
            )
        elif late_count == 1:
            self._add_alert(
                "WARNING", "GST Compliance",
                "Late GST Filing Detected",
                f"1 of your last 3 GST returns was filed late. "
                f"A late return attracts a fee of Rs 50/day under Section 47.",
                "Ensure next return is filed before the 20th deadline.",
                business_id
            )

        # Check unclaimed ITC
        total_available = sum(r.get("itc_available", 0) for r in gst_records)
        total_utilized = sum(r.get("itc_utilized", 0) for r in gst_records)
        unclaimed = total_available - total_utilized

        if unclaimed > 50000:
            self._add_alert(
                "WARNING", "Tax Optimization",
                f"Unclaimed ITC of Rs {unclaimed:,.0f} Detected",
                f"You have Rs {unclaimed:,.0f} in Input Tax Credit available "
                f"but not yet claimed. This is money you've already paid "
                f"that can be offset against your GST liability. The time to claim credit "
                f"on an invoice runs out on 30 November after its financial year ends, "
                f"or when you file that year's annual return, if that is sooner.",
                "Review your purchase invoices and claim the ITC that is still in time "
                "in your next GSTR-3B filing.",
                business_id
            )

        # Advance tax reminder. GST returns show sales and not profit, so there is no estimate of
        # the tax here, only the share of it that is due.
        share_due = ADVANCE_TAX_DUE.get(self.today.month)
        days_left = 15 - self.today.day
        if share_due and days_left >= 0:
            presumptive = ("" if share_due == 100 else
                           "Under presumptive taxation, the full amount is due by 15 March instead. ")
            self._add_alert(
                "INFO", "Advance Tax",
                f"Advance Tax Due {when(days_left)}",
                f"By 15 {self.today:%B}, you should have paid {share_due}% of your income tax for "
                f"the year. This applies if that tax is Rs 10,000 or more after TDS. {presumptive}"
                f"Paying late or short adds interest under Sections 424 and 425 of the "
                f"Income-tax Act, 2025.",
                "Estimate your tax for the year with your CA and pay any shortfall before the deadline.",
                business_id
            )

    # ── Revenue Alerts ─────────────────────────────────────────────
    def check_revenue_alerts(self, gst_records: list, business_id: str):
        if len(gst_records) < 3:
            return

        revenues = [r.get("taxable_value", 0) for r in gst_records]

        # Check for a revenue drop, against the same month last year if there is one. Comparing with
        # the month before would report a drop every time the festival season ends.
        last_month = revenues[-1]
        if len(revenues) >= 13:
            earlier, earlier_name = revenues[-13], "the Same Month Last Year"
        else:
            earlier, earlier_name = revenues[-2], "the Month Before"

        if earlier > 0:
            drop_pct = ((earlier - last_month) / earlier) * 100
            comparison = (f"Last month's revenue was Rs {last_month:,.0f}, against "
                          f"Rs {earlier:,.0f} in {earlier_name.lower()}.")
            if drop_pct > 30:
                self._add_alert(
                    "CRITICAL", "Revenue",
                    f"Revenue Down {drop_pct:.0f}% on {earlier_name}",
                    f"{comparison} This may affect your loan eligibility and "
                    f"advance tax calculations.",
                    "Review top customers for payment delays. "
                    "Consider invoice discounting for immediate cash flow.",
                    business_id
                )
            elif drop_pct > 15:
                self._add_alert(
                    "WARNING", "Revenue",
                    f"Revenue Down {drop_pct:.0f}% on {earlier_name}",
                    comparison,
                    "Follow up on outstanding invoices and review "
                    "sales pipeline for next month.",
                    business_id
                )

        # Check revenue growth: the last 3 months against the same 3 months a year earlier.
        # Comparing with any other months would mistake the festival season for growth.
        year_ago_avg = np.mean(revenues[-15:-12]) if len(revenues) >= 15 else 0
        last_3_avg = np.mean(revenues[-3:])
        if year_ago_avg > 0:
            growth = ((last_3_avg - year_ago_avg) / year_ago_avg) * 100
            if growth > 25:
                self._add_alert(
                    "POSITIVE", "Revenue",
                    f"Strong Revenue Growth of {growth:.0f}%",
                    f"Your average monthly revenue over the last 3 months was "
                    f"Rs {last_3_avg:,.0f}, up from Rs {year_ago_avg:,.0f} in the "
                    f"same months a year earlier — a growth of {growth:.0f}%.",
                    "Consider applying for a higher credit limit or "
                    "MUDRA Tarun loan to fund this growth.",
                    business_id
                )

        # Composition scheme limit: Rs 1.5 crore a year for sellers of goods in most states
        annual_revenue_estimate = np.mean(revenues[-12:]) * 12
        if 13500000 < annual_revenue_estimate <= 15000000:
            self._add_alert(
                "INFO", "GST Compliance",
                "Approaching GST Composition Scheme Limit",
                f"Your estimated annual turnover of "
                f"Rs {annual_revenue_estimate:,.0f} is approaching the Rs 1.5 crore "
                f"limit for the GST composition scheme (Rs 75 lakh in some states). "
                f"A business above the limit can't use the scheme.",
                "If you use the scheme or plan to join it, ask your CA what "
                "changes when you cross the limit.",
                business_id
            )

    # ── Loan Eligibility Alerts ────────────────────────────────────
    def check_loan_eligibility_alerts(self, gst_records: list,
                                       business_profile: dict,
                                       business_id: str):
        if len(gst_records) < 6:
            return

        revenues = [r.get("taxable_value", 0) for r in gst_records[-6:]]
        avg_monthly = np.mean(revenues)
        annual_estimate = avg_monthly * 12
        on_time_rate = sum(1 for r in gst_records[-6:]
                          if r.get("filed_on_time", True)) / 6

        # MUDRA loan eligibility
        if on_time_rate >= 0.8 and avg_monthly > 0:
            if annual_estimate < 1000000:
                category = "Shishu (up to Rs 50,000)"
                amount = 50000
            elif annual_estimate < 5000000:
                category = "Kishore (Rs 50,001 - Rs 5 Lakh)"
                amount = 500000
            else:
                category = "Tarun (Rs 5 Lakh - Rs 10 Lakh)"
                amount = 1000000

            self._add_alert(
                "POSITIVE", "Loan Eligibility",
                f"You May Qualify for MUDRA {category}",
                f"Based on your GST filing history ({on_time_rate*100:.0f}% "
                f"on-time) and average monthly revenue of "
                f"Rs {avg_monthly:,.0f}, you appear eligible for a "
                f"MUDRA loan up to Rs {amount:,.0f}.",
                "Visit your nearest bank branch with last 6 months "
                "GST returns, bank statements, and Udyam certificate.",
                business_id
            )

    # ── Cash Flow Alerts ───────────────────────────────────────────
    def check_cashflow_alerts(self, gst_records: list, business_id: str):
        if len(gst_records) < 3:
            return

        recent = gst_records[-3:]
        avg_gst_payment = np.mean([r.get("net_gst_payable", 0)
                                   for r in recent])

        # Estimate next month's GST liability
        next_month_gst = avg_gst_payment * 1.05  # 5% buffer

        if next_month_gst > 10000:
            due_date = self.today.replace(day=20)
            if due_date < self.today:
                due_date = (due_date + timedelta(days=31)).replace(day=20)  # The next month's 20th

            self._add_alert(
                "INFO", "Cash Flow",
                f"GST Payment of ~Rs {next_month_gst:,.0f} Due {when((due_date - self.today).days)}",
                f"Based on your last 3 months average, your next GST "
                f"payment is estimated at Rs {next_month_gst:,.0f}. "
                f"Ensure sufficient balance in your current account.",
                f"Keep Rs {next_month_gst*1.1:,.0f} reserved in your "
                f"account for GST payment by the 20th.",
                business_id
            )

    # ── Main Alert Generator ───────────────────────────────────────
    def generate_all_alerts(self, business_id: str,
                             gst_records: list,
                             business_profile: dict) -> list:
        self.alerts = []  # Reset

        self.check_gst_filing_alerts(gst_records, business_id)
        self.check_revenue_alerts(gst_records, business_id)
        self.check_loan_eligibility_alerts(gst_records, business_profile, business_id)
        self.check_cashflow_alerts(gst_records, business_id)

        # Sort: CRITICAL first, then WARNING, INFO, POSITIVE
        priority = {"CRITICAL": 0, "WARNING": 1, "INFO": 2, "POSITIVE": 3}
        self.alerts.sort(key=lambda x: priority.get(x["type"], 4))

        return self.alerts

    def print_alerts(self, business_name: str = ""):
        print(f"\n{'='*55}")
        print(f"Proactive Alerts — {business_name}")
        print(f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}")
        print(f"{'='*55}")

        if not self.alerts:
            print("✅ No alerts — business looks healthy!")
            return

        for alert in self.alerts:
            print(f"\n{alert['icon']} [{alert['type']}] {alert['title']}")
            print(f"   Category : {alert['category']}")
            print(f"   Detail   : {alert['message']}")
            print(f"   Action   : {alert['action']}")

        counts = {}
        for a in self.alerts:
            counts[a["type"]] = counts.get(a["type"], 0) + 1

        print(f"\n{'='*55}")
        print(f"Summary: ", end="")
        for t, c in counts.items():
            icons = {"CRITICAL":"🔴","WARNING":"🟠","INFO":"🟡","POSITIVE":"🟢"}
            print(f"{icons.get(t,'')} {c} {t}  ", end="")
        print(f"\n{'='*55}")


# ── Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.database.db import get_gst_returns, list_businesses

    alert_system = ProactiveAlertSystem()

    for profile in list_businesses():
        bid = profile["business_id"]
        alerts = alert_system.generate_all_alerts(bid, get_gst_returns(bid), profile)
        alert_system.print_alerts(profile["name"])
