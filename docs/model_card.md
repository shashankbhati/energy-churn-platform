# Model card: `churn_model` (LightGBM)

| | |
|---|---|
| **Purpose** | Rank customers by their risk of leaving within 3 months, to target retention contacts |
| **Not for** | Pricing individual customers, or any decision without human review. It predicts churn **risk**, not whether an offer will work (that needs uplift modelling or an A/B test). |
| **Owner / registry** | `workspace.churn_ml.churn_model`. Production version = alias `@champion`. |
| **Training data** | BCG PowerCo SME customers, snapshot 2016-01-01, 14,606 customers, 9.7% churn |
| **Features** | About 60 point-in-time features: consumption, margins, contract timing, 2015 price level, change and volatility, channel and campaign. Labels are kept in a separate table. |
| **Algorithm** | LightGBM in an sklearn pipeline (one-hot with rare-category pooling, native handling of missing values) |
| **Validation** | Stratified 5-fold CV (ROC-AUC 0.698 ± 0.031) plus a stratified holdout |

## Performance (holdout)

| Metric | Value |
|---|---|
| ROC-AUC | 0.718 |
| PR-AUC (base rate 0.097) | 0.363 |
| Precision in top 10% | 34.9% |
| Lift in top 10% | 3.6× |
| Brier score | 0.076 |

**Decision threshold:** chosen from campaign economics (contact €5, offer €20, save rate 30%, value = 2 years of net margin). It's stored as the `decision_threshold` tag on the model version.

## Limitations
- **One snapshot, so no out-of-time validation.** Performance on future months is unproven until labels arrive.
- **Weak response to price increases:** only 4% of customers had a price rise in 2015, so the model barely reacts to price shocks (shown by the simulation in notebook 09).
- SME customers from 2015; hashed categorical codes.
- Calibration: slight over-prediction in the highest-risk decile.

## Monitoring and retraining
- **Monthly:** PSI per feature and for the score, against the training snapshot. Status: < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant. Results go to `churn_ml.monitoring_psi`.
- **Quarterly, once labels arrive:** realised AUC and lift against the values above.
- **Retraining triggers:** significant drift on important features, falling realised lift, or business shocks (price campaigns, market crises).
- **Promotion:** only through the champion/challenger gate. PR-AUC must improve by at least 0.005 with no guard metric (ROC-AUC, lift) dropping by more than 2%. Rollback means moving the alias back.

## Ethical considerations
- No personal data about individuals. The customers are businesses, and the IDs are hashed.
- Before using this on household customers: check score and contact rates across customer groups (region, tenure, vulnerable customers), and make sure retention offers don't systematically skip particular groups.
