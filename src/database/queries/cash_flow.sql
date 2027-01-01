-- Money in and money out of the bank account each month, and what was left of it.
SELECT
    strftime('%Y-%m-01', txn_date) AS month_start,
    ROUND(SUM(CASE WHEN txn_type = 'CREDIT' THEN amount ELSE 0 END), 2) AS money_in,
    ROUND(SUM(CASE WHEN txn_type = 'DEBIT' THEN amount ELSE 0 END), 2) AS money_out,
    ROUND(SUM(CASE WHEN txn_type = 'CREDIT' THEN amount ELSE -amount END), 2) AS money_left
FROM bank_transactions
WHERE business_id = :business_id
GROUP BY month_start
ORDER BY month_start;
