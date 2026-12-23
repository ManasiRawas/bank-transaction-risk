-- One row per customer and week. Every baseline looks at earlier weeks only, so no future data leaks in.
CREATE OR REPLACE TABLE features AS
WITH tx AS (
    SELECT *, date_trunc('week', ts)::DATE AS week, country LIKE 'T3-%' AS risky,
           MIN(ts) OVER (PARTITION BY customer_id, counterparty) = ts AS new_party
    FROM transactions
), grid AS (
    SELECT c.*, w.week FROM customers c CROSS JOIN (SELECT DISTINCT week FROM tx) w
), agg AS (
    SELECT customer_id, week, COUNT(*) AS tx_count,
           SUM(amount) FILTER (WHERE direction = 'in') AS amount_in,
           SUM(amount) FILTER (WHERE direction = 'out') AS amount_out,
           SUM(amount) FILTER (WHERE direction = 'out' AND channel IN ('wire', 'cash')) AS fast_out,
           SUM(amount) FILTER (WHERE direction = 'in' AND channel = 'cash') AS cash_in,
           COUNT(*) FILTER (WHERE direction = 'in' AND channel = 'cash' AND amount >= 0.7 * $limit AND amount < $limit) AS near_limit_cash,
           COUNT(DISTINCT counterparty) FILTER (WHERE direction = 'in' AND channel <> 'cash') AS senders,
           COUNT(DISTINCT counterparty) FILTER (WHERE direction = 'in' AND channel <> 'cash' AND new_party) AS new_senders,
           SUM(amount) FILTER (WHERE direction = 'out' AND risky) AS risky_out,
           MAX(amount) AS largest_tx, MAX(ts) AS last_tx
    FROM tx GROUP BY ALL
), full_grid AS (
    SELECT g.customer_id, g.week, g.segment, g.declared_weekly_income, g.account_age_days, g.pep,
           COALESCE(tx_count, 0) AS tx_count, COALESCE(amount_in, 0) AS amount_in, COALESCE(amount_out, 0) AS amount_out,
           COALESCE(fast_out, 0) AS fast_out, COALESCE(cash_in, 0) AS cash_in, COALESCE(near_limit_cash, 0) AS near_limit_cash,
           COALESCE(senders, 0) AS senders, COALESCE(new_senders, 0) AS new_senders, COALESCE(risky_out, 0) AS risky_out,
           COALESCE(largest_tx, 0) AS largest_tx, last_tx
    FROM grid g LEFT JOIN agg a USING (customer_id, week)
)
SELECT * EXCLUDE (last_tx),
       COALESCE(AVG(amount_in) OVER past, 0) AS usual_in,
       amount_in / (100 + COALESCE(AVG(amount_in) OVER past, 0)) AS in_vs_usual,
       amount_in / (100 + 4 * declared_weekly_income) AS in_vs_income,
       LEAST(amount_out, amount_in) / (100 + amount_in) AS pass_through,
       LEAST(fast_out, amount_in) / (100 + amount_in) AS fast_pass_through,
       COALESCE(AVG(near_limit_cash) OVER past, 0) AS usual_near_limit,
       COALESCE(AVG(senders) OVER past, 0) AS usual_senders,
       -- no earlier activity: count from the start of the data, so a brand-new account is not called dormant
       date_diff('day', COALESCE(MAX(last_tx) OVER (PARTITION BY customer_id ORDER BY week ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)::DATE,
                                 MIN(week) OVER ()), week) AS idle_days
FROM full_grid
WINDOW past AS (PARTITION BY customer_id ORDER BY week ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING);
