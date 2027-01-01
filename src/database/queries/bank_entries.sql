-- Single bank entries, the newest or the largest first. A filter that is empty lets everything through.
SELECT
    txn_date,
    description,
    category,
    CASE WHEN txn_type = 'CREDIT' THEN amount END AS money_in,
    CASE WHEN txn_type = 'DEBIT' THEN amount END AS money_out,
    balance
FROM bank_transactions
WHERE business_id = :business_id
  AND (:txn_type = '' OR txn_type = :txn_type)
  AND (:category = '' OR category = :category COLLATE NOCASE)
  AND strftime('%Y-%m', txn_date) BETWEEN :from_month AND :to_month
ORDER BY
    CASE WHEN :largest_first THEN amount END DESC,
    txn_date DESC,
    transaction_id DESC;
