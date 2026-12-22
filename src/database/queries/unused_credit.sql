-- Input tax credit left unused each month, with a running total.
SELECT
    period_start,
    itc_available AS credit_available,
    itc_utilized AS credit_used,
    ROUND(itc_available - itc_utilized, 2) AS unused,
    ROUND(SUM(itc_available - itc_utilized) OVER (ORDER BY period_start), 2) AS unused_so_far
FROM gst_returns
WHERE business_id = :business_id
ORDER BY period_start;
