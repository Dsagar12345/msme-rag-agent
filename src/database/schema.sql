-- src/database/schema.sql
-- Three tables and one view. Anything that can be worked out from the stored facts, such as
-- how many days late a return was, is calculated in the view and never stored twice.

CREATE TABLE businesses (
    business_id          TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    industry             TEXT NOT NULL,
    gstin                TEXT NOT NULL UNIQUE CHECK (length(gstin) = 15),
    state                TEXT NOT NULL,
    registration_year    INTEGER NOT NULL,
    business_size        TEXT NOT NULL CHECK (business_size IN ('Micro', 'Small', 'Medium')),
    monthly_revenue_base INTEGER NOT NULL CHECK (monthly_revenue_base > 0),
    gst_registered       INTEGER NOT NULL CHECK (gst_registered IN (0, 1)),
    created_at           TEXT NOT NULL
);

-- One row per business per month, as filed in GSTR-3B.
CREATE TABLE gst_returns (
    business_id     TEXT NOT NULL REFERENCES businesses (business_id) ON DELETE CASCADE,
    period_start    TEXT NOT NULL CHECK (period_start LIKE '____-__-01'),
    taxable_value   REAL NOT NULL CHECK (taxable_value >= 0),
    cgst_collected  REAL NOT NULL CHECK (cgst_collected >= 0),
    sgst_collected  REAL NOT NULL CHECK (sgst_collected >= 0),
    igst_collected  REAL NOT NULL CHECK (igst_collected >= 0),
    itc_available   REAL NOT NULL CHECK (itc_available >= 0),
    itc_utilized    REAL NOT NULL CHECK (itc_utilized >= 0),
    net_gst_payable REAL NOT NULL CHECK (net_gst_payable >= 0),
    due_date        TEXT NOT NULL,
    filing_date     TEXT NOT NULL,
    PRIMARY KEY (business_id, period_start),
    -- A business can't use more input tax credit than it has, or more than the tax it owes.
    -- The 0.01 allows for rounding to the paisa.
    CHECK (itc_utilized <= itc_available),
    CHECK (itc_utilized <= cgst_collected + sgst_collected + igst_collected + 0.01)
);

CREATE TABLE bank_transactions (
    transaction_id INTEGER PRIMARY KEY,
    business_id    TEXT NOT NULL REFERENCES businesses (business_id) ON DELETE CASCADE,
    txn_date       TEXT NOT NULL,
    description    TEXT NOT NULL,
    txn_type       TEXT NOT NULL CHECK (txn_type IN ('CREDIT', 'DEBIT')),
    category       TEXT NOT NULL,
    amount         REAL NOT NULL CHECK (amount > 0),
    balance        REAL NOT NULL  -- as printed on the bank statement, after this entry
);

-- Every bank query filters by business and then groups or sorts by date.
CREATE INDEX idx_bank_transactions_business_date ON bank_transactions (business_id, txn_date);

CREATE VIEW gst_return_details AS
SELECT
    r.business_id,
    b.name AS business_name,
    r.period_start,
    strftime('%m-%Y', r.period_start) AS return_period,
    r.taxable_value,
    r.cgst_collected,
    r.sgst_collected,
    r.igst_collected,
    ROUND(r.cgst_collected + r.sgst_collected + r.igst_collected, 2) AS total_tax_collected,
    r.itc_available,
    r.itc_utilized,
    r.net_gst_payable,
    r.due_date,
    r.filing_date,
    r.filing_date <= r.due_date AS filed_on_time,
    MAX(0, CAST(julianday(r.filing_date) - julianday(r.due_date) AS INTEGER)) AS late_filing_days
FROM gst_returns AS r
JOIN businesses AS b ON b.business_id = r.business_id;
