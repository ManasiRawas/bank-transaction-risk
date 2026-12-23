"""
Risk model that ranks customer-weeks, so investigators start with the most suspicious.

Split by time: train on earlier weeks, then a gap, then test on later weeks. Customers already labelled in training
are left out of the test, so the score reflects new cases. Segment and PEP status are left out of the model's inputs:
they describe who someone is, not what the money did.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = {
    "near_limit_cash": "cash deposits just under the reporting limit", "in_vs_usual": "money in is far above this customer's normal",
    "in_vs_income": "money in is high for the declared income", "pass_through": "most of the money left again",
    "fast_pass_through": "money left by wire or cash", "senders": "many different senders", "new_senders": "many first-time senders",
    "risky_out": "payments to tier 3 jurisdictions", "idle_days": "account was silent before this", "cash_in": "high cash deposits",
    "largest_tx": "an unusually large single payment", "amount_in": "high total money in", "usual_near_limit": "pattern differs from past cash use",
    "usual_senders": "sender pattern differs from the past", "tx_count": "unusual number of transactions",
}
COLS = list(FEATURES)


def fit(f: pd.DataFrame) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=2.0,
                                       early_stopping=False, random_state=0)
    return m.fit(f[COLS], f.suspicious)


def explain(m, base: pd.DataFrame, rows: pd.DataFrame, top: int = 3) -> list[list[str]]:
    """For each alert, reset one feature at a time to its typical value and see how much the score falls."""
    typical = base[COLS].median()
    z = m.decision_function(rows[COLS])
    drop = np.column_stack([z - m.decision_function(rows[COLS].assign(**{c: typical[c]})) for c in COLS])
    return [[FEATURES[COLS[j]] for j in np.argsort(-d)[:top] if d[j] > 0.05] for d in drop]


def at_capacity(f: pd.DataFrame, score: str, per_week: int) -> dict:
    """Quality when investigators can open `per_week` alerts each week."""
    top = f.sort_values(score, ascending=False).groupby("week").head(per_week)
    top = top[top[score] > 0]
    return {"alerts": len(top), "precision": float(top.suspicious.mean()), "recall": float(top.suspicious.sum() / f.suspicious.sum()),
            "customers_found": float(top[top.suspicious].customer_id.nunique() / f[f.suspicious].customer_id.nunique())}


def ranking(f: pd.DataFrame, score: str) -> dict:
    return {"roc_auc": float(roc_auc_score(f.suspicious, f[score])), "average_precision": float(average_precision_score(f.suspicious, f[score]))}
