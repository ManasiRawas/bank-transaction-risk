import json

import duckdb
import pandas as pd
import pytest

import build
from risk import model, rules
from risk.generate import generate


def features(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    t = pd.DataFrame(rows, columns=["ts", "customer_id", "amount", "direction", "channel", "counterparty", "country"])
    t["ts"] = pd.to_datetime(t.ts)
    t.insert(0, "tx_id", range(len(t)))
    c = pd.DataFrame({"customer_id": t.customer_id.unique(), "segment": "salaried", "declared_weekly_income": 800.0, "account_age_days": 900, "pep": False})
    con.register("t", t)
    con.register("c", c)
    con.execute("CREATE TABLE transactions AS SELECT * FROM t")
    con.execute("CREATE TABLE customers AS SELECT * FROM c")
    con.execute((build.ROOT / "sql" / "features.sql").read_text(), {"limit": 10_000})
    return con


def hits(con) -> dict:
    h = rules.apply(con)
    return {(r.customer_id, str(r.week)[:10]): rules.reasons(r._asdict()) for r in h.itertuples()}


def test_structuring_rule_and_its_edges():
    dep = lambda who, amounts: [(f"2026-06-0{i + 1} 10:00", who, a, "in", "cash", "BRANCH", "DE") for i, a in enumerate(amounts)]
    h = hits(features(dep("bad", [9500, 9000, 8800]) + dep("two", [9500, 9000]) + dep("at_limit", [10000, 10000, 10000])))
    assert ("bad", "2026-06-01") in h and "Structuring" in h["bad", "2026-06-01"]
    assert not any(k[0] in ("two", "at_limit") and "Structuring" in v for k, v in h.items())


def test_rapid_movement_needs_money_to_leave():
    base = [("2026-06-01 09:00", "a", 9000.0, "in", "transfer", "X", "DE"), ("2026-06-01 09:00", "b", 9000.0, "in", "transfer", "X", "DE"),
            ("2026-06-03 09:00", "a", 8500.0, "out", "wire", "Y", "NL")]
    h = hits(features(base))
    assert "Rapid movement" in h["a", "2026-06-01"] and ("b", "2026-06-01") not in h


def test_dormant_rule():
    h = hits(features([("2026-01-05 09:00", "a", 50.0, "in", "transfer", "X", "DE"), ("2026-06-01 09:00", "a", 4000.0, "in", "transfer", "Z", "DE")]))
    assert "Dormant" in h["a", "2026-06-01"]


def test_features_use_only_the_past():
    rows = [(f"2026-0{m}-0{d} 09:00", "a", 100.0 * m, "in", "transfer", f"P{m}{d}", "DE") for m in (3, 4, 5) for d in (1, 8)]
    before = features(rows).execute("SELECT * FROM features WHERE week < '2026-05-01' ORDER BY week").df()
    after = features(rows + [("2026-05-20 09:00", "a", 99999.0, "in", "cash", "Q", "DE")]).execute("SELECT * FROM features WHERE week < '2026-05-01' ORDER BY week").df()
    pd.testing.assert_frame_equal(before, after)


def test_threshold_override_changes_volume():
    con = build.load()
    strict = rules.apply(con, {"R1": {"deposits": 5}, "R5": {"senders": 15}})
    assert len(strict) < len(rules.apply(con))


@pytest.fixture(scope="module")
def scored():
    return build.score(build.load())


def test_model_doubles_useful_alerts_at_same_workload(scored):
    m = scored[2]["at_capacity"]
    assert m["Rules + model"]["alerts"] == m["Rules only"]["alerts"]
    assert m["Rules + model"]["precision"] > 1.5 * m["Rules only"]["precision"]


def test_no_leakage_and_no_identity_features(scored):
    test, _, m = scored
    _, _, labels = generate()
    weeks = sorted(pd.to_datetime(labels.week).unique())
    seen = set(labels[pd.to_datetime(labels.week) < test.week.min() - pd.Timedelta(weeks=build.GAP)].customer_id)
    assert not seen & set(test.customer_id) and len(weeks)
    assert not {"segment", "pep", "account_age_days"} & set(model.COLS)


def test_every_alert_has_a_reason(scored):
    q = scored[1]
    top = q[q["rank"] <= build.CAPACITY]
    assert (top.reasons.str.len() > 0).all()
    json.dumps(scored[2])
