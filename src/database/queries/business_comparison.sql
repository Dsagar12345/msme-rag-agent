-- All businesses side by side, ranked by how often they file GST returns on time.
SELECT
    RANK() OVER (ORDER BY AVG(filed_on_time) DESC) AS filing_rank,
    business_name,
    SUM(filed_on_time) AS on_time,
    COUNT(*) AS returns,
    MAX(late_filing_days) AS longest_delay_days,
    ROUND(SUM(taxable_value), 2) AS total_sales,
    ROUND(SUM(net_gst_payable), 2) AS gst_paid_in_cash,
    ROUND(SUM(itc_available - itc_utilized), 2) AS unused_credit
FROM gst_return_details
GROUP BY business_id, business_name
ORDER BY filing_rank, business_name;
