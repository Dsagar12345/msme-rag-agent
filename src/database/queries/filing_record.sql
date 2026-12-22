-- Days late for each GST return. Zero means it was filed by the due date.
SELECT
    period_start,
    due_date,
    filing_date,
    late_filing_days AS days_late
FROM gst_return_details
WHERE business_id = :business_id
ORDER BY period_start;
