-- The first and last month with figures, in the GST returns and in the bank entries.
SELECT
    'returns' AS source,
    strftime('%Y-%m', MIN(period_start)) AS first_month,
    strftime('%Y-%m', MAX(period_start)) AS last_month
FROM gst_returns
WHERE business_id = :business_id
UNION ALL
SELECT
    'bank',
    strftime('%Y-%m', MIN(txn_date)),
    strftime('%Y-%m', MAX(txn_date))
FROM bank_transactions
WHERE business_id = :business_id;
