"""Monitoring scenarios. Each is one readable condition with tunable thresholds."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Rule:
    code: str
    name: str
    why: str
    sql: str                                   # uses {threshold names}
    params: dict = field(default_factory=dict)

    def condition(self, **override) -> str:
        return self.sql.format(**{**self.params, **override})


RULES = [
    Rule("R1", "Structuring", "Several cash deposits just under the reporting limit", "near_limit_cash >= {deposits}", {"deposits": 3}),
    Rule("R2", "Rapid movement", "Large money in, most of it straight out again", "amount_in >= {amount} AND pass_through >= {share} AND in_vs_usual >= {jump}",
         {"amount": 5000, "share": 0.8, "jump": 3}),
    Rule("R3", "High-risk jurisdiction", "Payments to tier 3 jurisdictions", "risky_out >= {amount}", {"amount": 1500}),
    Rule("R4", "Dormant account reactivated", "Long silence, then significant money in", "idle_days >= {days} AND amount_in >= {amount}", {"days": 45, "amount": 3000}),
    Rule("R5", "Many new senders", "Money pooled from many people for the first time", "new_senders >= {senders} AND senders >= 2 * usual_senders", {"senders": 8}),
]


def apply(con, overrides: dict[str, dict] | None = None) -> pd.DataFrame:
    """Customer-weeks that hit at least one rule, with one boolean column per rule."""
    o = overrides or {}
    cols = ", ".join(f"({r.condition(**o.get(r.code, {}))}) AS {r.code}" for r in RULES)
    hits = " + ".join(f"{r.code}::INT" for r in RULES)
    return con.execute(f"SELECT * FROM (SELECT customer_id, week, {cols}, {hits} AS rule_hits FROM features) WHERE rule_hits > 0 ORDER BY week, customer_id").df()


def reasons(row) -> str:
    return "; ".join(r.name for r in RULES if row.get(r.code))
