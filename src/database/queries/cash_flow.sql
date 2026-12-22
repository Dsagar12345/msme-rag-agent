-- Money in and money out of the bank account each month.
SELECT
    strftime('%Y-%m-01', txn_date) AS month_start,
    ROUND(SUM(CASE WHEN txn_type = 'CREDIT' THEN amount ELSE 0 END), 2) AS money_in,
    ROUND(SUM(CASE WHEN txn_type = 'DEBIT' THEN amount ELSE 0 END), 2) AS money_out
FROM bank_transactions
WHERE business_id = :business_id
GROUP BY month_start
ORDER BY month_start;
