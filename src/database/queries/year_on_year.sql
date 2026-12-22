-- Each month against the same month a year earlier, so a festival month is only
-- ever compared with another festival month.
SELECT
    this_year.period_start,
    last_year.taxable_value AS sales_a_year_earlier,
    this_year.taxable_value AS sales,
    ROUND(100.0 * (this_year.taxable_value - last_year.taxable_value)
          / last_year.taxable_value, 1) AS change_pct
FROM gst_returns AS this_year
JOIN gst_returns AS last_year
  ON last_year.business_id = this_year.business_id
 AND last_year.period_start = date(this_year.period_start, '-1 year')
WHERE this_year.business_id = :business_id
ORDER BY this_year.period_start;
