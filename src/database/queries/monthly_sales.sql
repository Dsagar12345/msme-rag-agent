-- Monthly sales, the change from the month before, and the average of the last three months.
SELECT
    period_start,
    taxable_value AS sales,
    ROUND(100.0 * (taxable_value - LAG(taxable_value) OVER months)
          / LAG(taxable_value) OVER months, 1) AS change_pct,
    CASE WHEN COUNT(*) OVER last_three = 3
         THEN ROUND(AVG(taxable_value) OVER last_three, 2)
    END AS three_month_average
FROM gst_returns
WHERE business_id = :business_id
WINDOW
    months AS (ORDER BY period_start),
    last_three AS (ORDER BY period_start ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
ORDER BY period_start;
