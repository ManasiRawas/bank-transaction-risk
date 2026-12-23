# Bank transaction risk dashboard

**[Open the live app](https://manasi-bank-risk.streamlit.app)** · [![CI](https://github.com/ManasiRawas/bank-transaction-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/ManasiRawas/bank-transaction-risk/actions/workflows/ci.yml)

**Transaction monitoring for money-laundering risk:** SQL features and rules, a risk model that ranks alerts, an investigator queue with reasons, and threshold tuning. Streamlit app plus a Power BI kit.

![queue](docs/queue.png)

## Result

Same workload for both approaches: 25 alerts a week, over 11 later weeks the model never saw.

| | Rules only | Rules + model |
|---|---|---|
| Alerts that are real | 49% | **94%** |
| Suspicious customers found | 49% | **81%** |
| Average precision | 0.38 | **0.90** |

Rules alone would raise 104 alerts a week, of which 22% are real.

> The data is simulated, so patterns are cleaner than in life. Expect lower numbers on real transactions. The comparison between methods is the useful part.

## How it works

```mermaid
flowchart LR
  T[1.2M transactions] --> F[SQL features<br/>one row per customer-week]
  F --> R[5 rules<br/>structuring, rapid movement, ...]
  F --> M[Gradient boosting<br/>15 behaviour features]
  R --> Q[Ranked queue<br/>with reasons]
  M --> Q
  Q --> S[Streamlit]
  Q --> P[Power BI star schema]
```

- **Features** compare each customer with their own past 8 weeks, in DuckDB window functions. A test proves that adding future transactions changes nothing in earlier rows.
- **Hard negatives.** Cash-heavy shops, house purchases, group collections and family support abroad are in the data on purpose, because they look suspicious and are not.
- **Honest split.** Train on earlier weeks, leave a gap, test on later ones, and drop customers already known from training. A quarter of the true cases are unlabelled in training, as in a real bank.
- **No identity features.** Customer segment and PEP status are kept out of the model. The app compares each group's share of alerts with its share of suspicious cases.
- **Reasons for every alert**, from resetting one feature at a time to its typical value.
- **Threshold tuning** shows the trade between workload and missed cases (above-the-line / below-the-line testing).

## Run it

```bash
pip install -r requirements-dev.txt
python build.py
streamlit run app.py
pytest -q
```

**Power BI:** `powerbi/` has the star schema, DAX measures and a page-by-page build guide.

**Limits:** jurisdictions are placeholder codes, so no real country is implied. The model ranks alerts for people to investigate. It does not decide that anyone is guilty.

---
Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics) · [GitHub](https://github.com/ManasiRawas)
