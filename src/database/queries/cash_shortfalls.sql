-- Months when more money went out than came in, worst first.
WITH monthly AS (
    SELECT
        strftime('%Y-%m-01', txn_date) AS month_start,
        SUM(CASE WHEN txn_type = 'CREDIT' THEN amount ELSE 0 END) AS money_in,
        SUM(CASE WHEN txn_type = 'DEBIT' THEN amount ELSE 0 END) AS money_out
    FROM bank_transactions
    WHERE business_id = :business_id
    GROUP BY month_start
)
SELECT
    month_start,
    ROUND(money_in, 2) AS money_in,
    ROUND(money_out, 2) AS money_out,
    ROUND(money_out - money_in, 2) AS shortfall
FROM monthly
WHERE money_out > money_in
ORDER BY shortfall DESC;
