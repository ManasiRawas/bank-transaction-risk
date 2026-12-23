"""
Synthetic retail-bank transactions with labelled money-laundering patterns.

Real suspicious activity is confidential, so the patterns follow public typologies. Many normal customers look
similar on purpose (cash-heavy shops, landlords, people buying a home), otherwise detection would be too easy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START, WEEKS, REPORT_LIMIT = pd.Timestamp("2026-05-04"), 30, 10_000
COUNTRIES = ["DE", "NL", "FR", "IE", "IN", "UK", "US"]
RISKY = ["T3-A", "T3-B", "T3-C"]                    # placeholder codes for "tier 3" jurisdictions, no real country is implied
TYPES = ["structuring", "mule", "funnel", "high_risk_wires", "dormant_burst"]


def generate(customers: int = 6000, seed: int = 9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = np.array([f"C{i:05d}" for i in range(customers)])
    seg = rng.choice(["salaried", "student", "cash_business", "online_business", "retired"], customers, p=[0.52, 0.14, 0.09, 0.10, 0.15])
    income = np.select([seg == s for s in ("salaried", "student", "cash_business", "online_business", "retired")],
                       [rng.lognormal(6.8, 0.4, customers), rng.lognormal(5.4, 0.4, customers), rng.lognormal(8.0, 0.6, customers),
                        rng.lognormal(7.7, 0.7, customers), rng.lognormal(6.3, 0.35, customers)])     # per week
    cust = pd.DataFrame({"customer_id": ids, "segment": seg, "declared_weekly_income": income.round(0),
                         "account_age_days": rng.integers(30, 5000, customers), "pep": rng.random(customers) < 0.006,
                         "dormant": (rng.random(customers) < 0.04) & (seg != "cash_business")})
    tx: list[pd.DataFrame] = []

    def add(ci, day, amount, direction, channel, party, country):
        n = len(ci)
        full = lambda v: np.full(n, v) if np.isscalar(v) else v
        tx.append(pd.DataFrame({"ci": ci, "day": full(day), "amount": np.maximum(np.asarray(amount, float), 1).round(2), "direction": full(direction),
                                "channel": full(channel), "counterparty": full(party), "country": full(country)}))

    # ---- normal life
    live = np.flatnonzero(~cust.dormant.to_numpy())
    for w in range(WEEKS):
        d0 = 7 * w
        pay = live[(seg[live] != "salaried") | (w % 4 == 0)]
        amt = income[pay] * np.where(seg[pay] == "salaried", 4, 1) * rng.normal(1, 0.06, len(pay))
        plain = ~np.isin(seg[pay], ["cash_business", "online_business"])
        add(pay[plain], d0 + 1, amt[plain], "in", "transfer", np.char.add("EMP", (pay[plain] % 400).astype(str)), "DE")
        shops = live[seg[live] == "cash_business"]                                    # daily takings, some close to the limit
        k = rng.poisson(2.6, len(shops))
        ci = np.repeat(shops, k)
        add(ci, d0 + rng.integers(0, 7, len(ci)), income[ci] / 2.6 * rng.lognormal(0, 0.45, len(ci)), "in", "cash", "BRANCH", "DE")
        web = live[seg[live] == "online_business"]                                    # many small payers
        k = rng.poisson(7, len(web))
        ci = np.repeat(web, k)
        add(ci, d0 + rng.integers(0, 7, len(ci)), income[ci] / 7 * rng.lognormal(0, 0.8, len(ci)), "in", "transfer",
            np.char.add("P", rng.integers(0, 90_000, len(ci)).astype(str)), rng.choice(COUNTRIES, len(ci)))
        k = rng.poisson(5.5, len(live))
        ci = np.repeat(live, k)
        add(ci, d0 + rng.integers(0, 7, len(ci)), income[ci] / 7.5 * rng.lognormal(-0.2, 0.7, len(ci)), "out",
            rng.choice(["card", "transfer", "cash"], len(ci), p=[0.72, 0.23, 0.05]), np.char.add("M", rng.integers(0, 3000, len(ci)).astype(str)),
            rng.choice(COUNTRIES, len(ci), p=[0.7, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]))
        fam = rng.choice(live, 90, replace=False)                                     # family support to tier 3 places
        add(fam, d0 + 3, rng.lognormal(6.5, 0.8, 90), "out", "wire", np.char.add("FAM", fam.astype(str)), rng.choice(RISKY, 90))
        n = 130                                                                       # house, car and equipment purchases: money in, soon out
        big = rng.choice(live, n, replace=False)
        a = rng.lognormal(8.6, 0.8, n)
        add(big, d0 + rng.integers(0, 3, n), a, "in", "transfer", np.char.add("LOAN", rng.integers(0, 9000, n).astype(str)), rng.choice(COUNTRIES, n))
        add(big, d0 + rng.integers(3, 7, n), a * rng.uniform(0.5, 1.0, n), "out", rng.choice(["wire", "transfer", "cash"], n, p=[0.45, 0.4, 0.15]),
            np.char.add("SELLER", rng.integers(0, 9000, n).astype(str)), rng.choice(COUNTRIES, n))
        col = rng.choice(live, 45, replace=False)                                     # collecting for a group: trips, gifts, events
        ci = np.repeat(col, 4 + rng.poisson(5, 45))
        a = rng.lognormal(5.0, 0.8, len(ci))
        add(ci, d0 + rng.integers(0, 5, len(ci)), a, "in", "transfer", np.char.add("G", rng.integers(0, 90_000, len(ci)).astype(str)), "DE")
        tot = np.bincount(ci, a, customers)[col]
        add(col, d0 + 6, tot * rng.uniform(0.3, 1.0, 45), "out", rng.choice(["wire", "transfer", "card"], 45), "ORGANISER", rng.choice(COUNTRIES, 45))
        ci = np.repeat(rng.choice(live, 25, replace=False), rng.integers(1, 5, 25))   # private sales paid in cash
        add(ci, d0 + rng.integers(0, 7, len(ci)), rng.uniform(0.25, 0.99, len(ci)) * REPORT_LIMIT, "in", "cash", "BRANCH", "DE")
        back = rng.choice(np.flatnonzero(cust.dormant), 4)                            # dormant accounts used again for normal reasons
        add(back, d0 + 2, rng.lognormal(7.6, 0.8, 4), "in", "transfer", np.char.add("SELF", back.astype(str)), "DE")

    # ---- suspicious episodes, 2 to 4 weeks each
    labels = []
    bad = rng.choice(np.flatnonzero(seg != "cash_business"), 360, replace=False)
    dorm = set(np.flatnonzero(cust.dormant))
    for i, c in enumerate(bad):
        kind = "dormant_burst" if c in dorm else TYPES[i % 4]
        s, length = int(rng.integers(3, WEEKS)), int(rng.integers(2, 5))
        dose = rng.uniform(0.3, 1.2)                                                  # some are subtle
        for w in range(s, min(s + length, WEEKS)):
            d0, one = 7 * w, lambda n, c=c: np.full(n, c)
            if kind == "structuring":
                n = 2 + rng.poisson(2.2 * dose)
                a = rng.uniform(0.70, 0.99, n) * REPORT_LIMIT
                add(one(n), d0 + rng.integers(0, 6, n), a, "in", "cash", "BRANCH", "DE")
                add(one(1), d0 + 6, [a.sum() * rng.uniform(0.4, 0.98)], "out", rng.choice(["wire", "transfer"]), f"X{c % 40}", rng.choice(COUNTRIES))
            elif kind == "mule":
                n = 1 + rng.poisson(2 * dose)
                a = rng.lognormal(7.9, 0.5, n) * dose
                day = d0 + rng.integers(0, 5, n)
                add(one(n), day, a, "in", "transfer", np.char.add("V", rng.integers(0, 5000, n).astype(str)), rng.choice(COUNTRIES, n))
                add(one(n), day + 1, a * rng.uniform(0.55, 0.97, n), "out", rng.choice(["wire", "cash", "transfer"], n), f"X{c % 40}", rng.choice(COUNTRIES, n))
            elif kind == "funnel":
                n = 4 + rng.poisson(9 * dose)
                a = rng.lognormal(5.9, 0.5, n)
                add(one(n), d0 + rng.integers(0, 5, n), a, "in", "transfer", np.char.add("V", rng.integers(0, 9000, n).astype(str)), "DE")
                add(one(1), d0 + 6, [a.sum() * rng.uniform(0.5, 0.98)], "out", rng.choice(["wire", "transfer"]), f"X{c % 40}", rng.choice(COUNTRIES))
            elif kind == "high_risk_wires":
                n = 1 + rng.poisson(1.4 * dose)
                a = rng.lognormal(7.7, 0.5, n) * dose
                add(one(n), d0 + rng.integers(0, 4, n), a * 1.03, "in", "transfer", np.char.add("V", rng.integers(0, 5000, n).astype(str)), "DE")
                add(one(n), d0 + rng.integers(3, 7, n), a, "out", "wire", np.char.add("O", rng.integers(0, 300, n).astype(str)), rng.choice(RISKY, n))
            else:
                n = 2 + rng.poisson(2 * dose)
                a = rng.lognormal(8.0, 0.5, n) * dose
                add(one(n), d0 + rng.integers(0, 5, n), a, "in", "transfer", np.char.add("V", rng.integers(0, 5000, n).astype(str)), rng.choice(COUNTRIES, n))
                add(one(1), d0 + 6, [a.sum() * 0.95], "out", rng.choice(["wire", "transfer"]), f"X{c % 40}", rng.choice(COUNTRIES))
            labels.append((ids[c], START + pd.Timedelta(weeks=w), kind))
    t = pd.concat(tx, ignore_index=True)
    t = t[t.day < 7 * WEEKS]
    t["ts"] = START + pd.to_timedelta(t.day, unit="D") + pd.to_timedelta(rng.integers(7 * 3600, 22 * 3600, len(t)), unit="s")
    t["customer_id"] = ids[t.ci]
    t = t.sort_values("ts", ignore_index=True)
    t.insert(0, "tx_id", np.arange(1, len(t) + 1))
    return (t[["tx_id", "ts", "customer_id", "amount", "direction", "channel", "counterparty", "country"]], cust.drop(columns="dormant"),
            pd.DataFrame(labels, columns=["customer_id", "week", "typology"]))
