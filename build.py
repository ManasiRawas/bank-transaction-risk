"""Build everything the dashboard needs.   python build.py"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from risk import model, rules
from risk.generate import REPORT_LIMIT, generate

ROOT = Path(__file__).parent
OUT, PBI = ROOT / "output", ROOT / "powerbi" / "data"
TRAIN_WEEKS, GAP, CAPACITY = 18, 1, 25


def load() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, df in zip(("transactions", "customers", "labels"), generate()):
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
    con.execute((ROOT / "sql" / "features.sql").read_text(), {"limit": REPORT_LIMIT})
    return con


def score(con) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    f = con.execute("SELECT f.*, l.typology, l.typology IS NOT NULL AS suspicious FROM features f LEFT JOIN labels l USING (customer_id, week) ORDER BY week, customer_id").df()
    f["week"] = pd.to_datetime(f.week)
    f = f.merge(rules.apply(con).assign(week=lambda d: pd.to_datetime(d.week)), on=["customer_id", "week"], how="left")
    codes = [r.code for r in rules.RULES]
    f[codes] = f[codes].astype("boolean").fillna(False).astype(bool)
    f["rule_hits"] = f.rule_hits.fillna(0).astype(int)
    f["rule_score"] = f.rule_hits + f.amount_in.rank(pct=True) * (f.rule_hits > 0) * 0.99            # rules only: more hits first, then larger amounts
    weeks = np.sort(f.week.unique())
    train = f[f.week <= weeks[TRAIN_WEEKS - 1]]
    known = set(train[train.suspicious].customer_id)
    test = f[(f.week >= weeks[TRAIN_WEEKS + GAP]) & ~f.customer_id.isin(known)].copy()
    # banks only know the cases somebody confirmed, so a quarter of the true cases are left unlabelled in training
    missed = np.random.default_rng(1).random(len(train)) < 0.25
    m = model.fit(train.assign(suspicious=train.suspicious & ~missed))
    test["risk"] = m.predict_proba(test[model.COLS])[:, 1]
    # a rule hit is never dropped without a look: the best-ranked hits stay in the queue even if the model disagrees
    test["priority"] = test.risk + 0.02 * test.rule_hits
    hits = test[test.rule_hits > 0]
    metrics = {
        "transactions": con.execute("SELECT COUNT(*) FROM transactions").fetchall()[0][0], "customers": f.customer_id.nunique(),
        "test_weeks": int(test.week.nunique()), "test_customer_weeks": len(test), "suspicious_share": float(test.suspicious.mean()), "capacity_per_week": CAPACITY,
        "all_rule_alerts": {"alerts": len(hits), "per_week": len(hits) / test.week.nunique(), "precision": float(hits.suspicious.mean()),
                            "recall": float(hits.suspicious.sum() / test.suspicious.sum())},
        "at_capacity": {"Rules only": model.at_capacity(test, "rule_score", CAPACITY), "Rules + model": model.at_capacity(test, "priority", CAPACITY)},
        "ranking": {"Rules only": model.ranking(test, "rule_score"), "Rules + model": model.ranking(test, "priority")},
        "by_rule": [{"rule": r.name, "code": r.code, "alerts": int(hits[r.code].sum()), "precision": float(hits[hits[r.code]].suspicious.mean())} for r in rules.RULES],
        "by_typology": {}}
    top = test.sort_values("priority", ascending=False).groupby("week").head(CAPACITY)
    for t, g in test[test.suspicious].groupby("typology"):
        found = top[top.typology == t]
        metrics["by_typology"][t] = {"customer_weeks": len(g), "caught_by_rules": float((g.rule_hits > 0).mean()), "in_queue": len(found) / len(g)}
    share = lambda d: (top[top.segment == d].shape[0] / len(top), test[(test.segment == d)].shape[0] / len(test), test[test.suspicious & (test.segment == d)].shape[0] / max(1, test.suspicious.sum()))
    metrics["segments"] = {s: dict(zip(("share_of_alerts", "share_of_customers", "share_of_suspicious"), share(s))) for s in sorted(test.segment.unique())}
    q = test.sort_values("priority", ascending=False).groupby("week").head(60).sort_values(["week", "priority"], ascending=[True, False]).copy()
    q["rank"] = q.groupby("week").cumcount() + 1
    q["rules"] = [rules.reasons(r) for r in q.to_dict("records")]
    q["reasons"] = ["; ".join(x) for x in model.explain(m, train, q)]
    return test, q, metrics


def main() -> None:
    OUT.mkdir(exist_ok=True)
    PBI.mkdir(parents=True, exist_ok=True)
    con = load()
    test, q, metrics = score(con)
    codes = [r.code for r in rules.RULES]
    q.to_parquet(OUT / "queue.parquet", index=False)
    curve = ["week", "customer_id", "suspicious", "rule_hits", "near_limit_cash", "amount_in", "pass_through", "in_vs_usual", "risky_out", "idle_days", "new_senders", "senders", "usual_senders"]
    test[test.tx_count > 0][curve].to_parquet(OUT / "test_features.parquet", index=False)
    con.register("qc", q[["customer_id"]].drop_duplicates())
    con.execute(f"COPY (SELECT t.* FROM transactions t JOIN qc USING (customer_id) ORDER BY ts) TO '{OUT / 'queue_transactions.parquet'}' (FORMAT parquet)")
    weekly = con.execute("""SELECT date_trunc('week', ts)::DATE AS week, channel, direction, COUNT(*) AS transactions, ROUND(SUM(amount), 2) AS amount,
                            ROUND(SUM(amount) FILTER (WHERE country LIKE 'T3-%'), 2) AS tier3_amount FROM transactions GROUP BY ALL ORDER BY ALL""").df()
    weekly.to_parquet(OUT / "weekly.parquet", index=False)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # star schema for Power BI
    q[["week", "customer_id", "rank", "risk", "rule_hits", "amount_in", "amount_out", "suspicious", *codes]].to_csv(PBI / "fact_alerts.csv", index=False)
    weekly.to_csv(PBI / "fact_weekly_flows.csv", index=False)
    con.execute("SELECT c.* FROM customers c JOIN qc USING (customer_id)").df().to_csv(PBI / "dim_customer.csv", index=False)
    pd.DataFrame([{"code": r.code, "rule": r.name, "description": r.why} for r in rules.RULES]).to_csv(PBI / "dim_rule.csv", index=False)
    pd.DataFrame({"week": weekly.week.unique()}).assign(month=lambda d: pd.to_datetime(d.week).dt.strftime("%Y-%m")).to_csv(PBI / "dim_week.csv", index=False)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
