# Rolex Value Ranker

**Live site:** https://kychanbp.github.io/rolex-value-ranker/

Type a Rolex reference (or a nickname such as "Pepsi") and see:

- **Rank** among 149 references with enough listings
- **Value score (0–100)** — how well the model expects it to hold value against other references
- **Capital preservation** — chance it avoids the worst-performing third
- **Appreciation potential** — chance it lands in the best-performing third (average ≈ 33%)
- Median asking price in Nov 2022, Jan 2025 and Nov 2026, and better-ranked similar watches

All scores are **relative**. The model ranks references against each other; it does not forecast a price.

## Data

| Date | Source | Content |
|---|---|---|
| Nov 2022 | Kaggle — *Rolex on Chrono24* (vittoriohaardt) | ~87k Chrono24 listings |
| Jan–Feb 2025 | Kaggle — *Rolex watch listings* (jaepin) | ~113k unique Chrono24 listings |
| Nov 2026 | [timepiecehunter/used-rolex-prices](https://github.com/timepiecehunter/used-rolex-prices) (CC BY 4.0) | Worldwide median dealer asking price by reference |
| 2022 | Kaggle — *Rolex retail prices* (vittoriohaardt) | Rolex list prices |

`model/data/` holds only the per-reference medians derived from these sources.

## Method

1. Normalise reference numbers; per reference and date compute median asking price, listing count and price spread (min. 5 listings).
2. Labels: annual log return, return rank, return vs own family, best/worst third.
3. Features: case size, sport or dress, age, price level, listing share, price vs family, family, metal, generation, gem-set, chronograph, GMT, premium over retail, in catalogue.
4. Out-of-time test: train on Nov 2022 → Jan 2025 moves (569 refs), test on Jan 2025 → Nov 2026 moves (147 refs).
5. Site scores: models retrained on both periods and applied to Nov 2026 prices. Value score = average rank of ridge + gradient boosting; preservation/appreciation = average of logistic + gradient-boosting classifiers.

| Out-of-time result | Value |
|---|---|
| Rank correlation (ridge / GBM / RF) | 0.43–0.48 |
| Top fifth minus bottom fifth | ≈ +5.6 pts / year |
| AUC, best-holding third | 0.77 |

Strongest features: case size (smaller better), sport model (worse), past return, age, price level, supply.

`model/` contains the scripts (`build.py` → snapshots, `model.py` → backtests, `site_build.py` → `data.json`, `importance.py` → feature importance). Paths inside are absolute to the original workspace; adjust them to rerun.

## Limits

- Asking prices, not sale prices.
- The 2026 prices come from a different source; the 2025–26 result is likely somewhat too strong.
- Both periods follow the 2022 bubble; in a new boom sport models may lead again.
- No discontinuation data; one price per reference (dial, condition, papers ignored).

**Not financial advice.** Independent project, not affiliated with or endorsed by Rolex SA. "Rolex" and model names are trademarks of their owner, used only to identify the watches.
