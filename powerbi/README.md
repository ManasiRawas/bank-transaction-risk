# Power BI version

`python build.py` writes a small star schema to `powerbi/data/`.

**1. Load** all five CSVs with *Get data → Text/CSV* (or *Folder*).

**2. Relationships** (one to many, single direction)

| From | To |
|---|---|
| `dim_customer[customer_id]` | `fact_alerts[customer_id]` |
| `dim_week[week]` | `fact_alerts[week]` |
| `dim_week[week]` | `fact_weekly_flows[week]` |

`dim_rule` stays unconnected: use it as a slicer with the `Alerts for Rule` measure.

**3. Measures** are in `measures.dax`. Create a What-if parameter named `Capacity` (5 to 60, step 5, default 25).

**4. Pages**
1. *Overview*: cards for Value Moved, Tier 3 Value, Alerts in Queue; line of Cash Deposits by week; bar of Alerts for Rule by `dim_rule[rule]`.
2. *Alert queue*: table of `fact_alerts` filtered by rank ≤ Capacity, data bars on risk, drill-through to customer.
3. *Quality*: Precision and Recall against Capacity.

**5. Row-level security**: create a role on `dim_customer[segment]` so each team sees only its own customers, then test it with *View as*.
