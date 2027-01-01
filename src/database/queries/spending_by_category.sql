-- Where the money went: the total for each category and its share of all spending.
SELECT
    category,
    ROUND(SUM(amount), 2) AS spent,
    ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 1) AS share_pct
FROM bank_transactions
WHERE business_id = :business_id
  AND txn_type = 'DEBIT'
  AND strftime('%Y-%m', txn_date) BETWEEN :from_month AND :to_month
GROUP BY category
ORDER BY spent DESC;
