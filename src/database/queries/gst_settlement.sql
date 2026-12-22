-- How each month's GST was settled: part with input tax credit, the rest in cash.
SELECT
    period_start,
    total_tax_collected AS gst_on_sales,
    itc_utilized AS paid_with_credit,
    net_gst_payable AS paid_in_cash
FROM gst_return_details
WHERE business_id = :business_id
ORDER BY period_start;
