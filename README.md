# receipt-cat

Categorize bank and card transactions for small-business bookkeeping, with no LLM. It reads bank CSV exports and OFX/QFX files, cleans merchant names, applies your own rules, classifies the rest with a small from-scratch model that reports a calibrated confidence, finds recurring charges, and writes a CSV, a JSON file and a self-contained HTML report.

It is a companion to [ledger-recon](https://github.com/chasebuilds/ledger-recon): ledger-recon matches a bank statement to the books, and receipt-cat decides which account each line belongs to.

> **Not tax advice.** The default categories are loosely inspired by the expense lines of IRS Schedule C (Form 1040, "Profit or Loss From Business"). They are a bookkeeping aid. Ask a qualified tax professional how a transaction should be treated.

![receipt-cat HTML report, overview view](docs/report-overview.png)

| Recurring charges | Model and confusion matrix |
|---|---|
| ![Recurring view](docs/report-recurring.png) | ![Model view](docs/report-model.png) |

The screenshots are of the report built from the synthetic demo statement (`receipt-cat generate`). Every merchant in it is invented.

## Install

```bash
pip install -e .            # numpy is the only runtime dependency
pip install -e ".[dev]"     # adds pytest and ruff
pip install -e ".[baseline]"  # optional: scikit-learn, only used by `eval` as a comparison
```

Python 3.11 or newer.

## Usage

```bash
# 1. Make a synthetic 24-month statement: a labeled CSV, a bank-style CSV and an OFX file.
receipt-cat generate --out data

# 2. Train on labeled rows (any CSV with a category column, or the review CSVs from step 4).
receipt-cat train data/transactions_labeled.csv --model model.npz

# 3. Categorize a bank export (CSV, OFX or QFX). Rules run first, the model handles the rest.
receipt-cat categorize data/bank_export.csv --model model.npz --rules examples/rules.example.toml \
    --out out --report out/report.html

# 4. Active learning: export the least certain rows, label them, retrain.
receipt-cat review out/categorized.csv --n 25 --out review.csv
#    ...fill in the `label` column of review.csv...
receipt-cat train data/transactions_labeled.csv --labels review.csv --model model.npz

# Recurring charges on their own, the report from saved output, and the evaluation.
receipt-cat recurring data/statement.ofx
receipt-cat report out/categorized.json --model model.npz --out out/report.html
receipt-cat eval --out eval/results.md
```

If a CSV layout is detected wrongly, override it: `--map date=Posted,description=Payee,amount=Amt` (column names or 0-based indexes) and `--date-format %d/%m/%Y`.

### Rules

Rules live in TOML. Every condition in a rule must hold; the highest `priority` wins and ties go to the rule listed first.

```toml
[aliases]
"OFFICE SUPPLY DEPOT" = "Office Supply Depot"

[[rule]]
name = "rent on the first few days of the month"
category = "rent"
priority = 100
contains = ["PROPERTY MGMT", "REALTY"]   # exact = [...], regex = "...", field = "merchant" also work
amount_max = -500                       # signed; abs_amount = true compares magnitudes
day_max = 5                             # day-of-month window: day_min / day_max
```

See [examples/rules.example.toml](examples/rules.example.toml).

### Categories

| Key | Label | Inspired by |
|---|---|---|
| advertising | Advertising | Sch. C line 8 |
| car_truck | Car and truck | line 9 |
| contract_labor | Contract labor | line 11 |
| insurance | Insurance | line 15 |
| legal_professional | Legal and professional | line 17 |
| office_expense | Office expense | line 18 |
| rent | Rent or lease | line 20 |
| repairs | Repairs and maintenance | line 21 |
| supplies | Supplies | line 22 |
| taxes_licenses | Taxes and licenses | line 23 |
| travel | Travel | line 24a |
| meals | Meals | line 24b |
| utilities | Utilities | line 25 |
| software | Software subscriptions | line 27a (other) |
| bank_fees | Bank fees | line 27a (other) |
| owner_draw | Owner draw | equity, not an expense |
| income | Income | line 1 |
| transfers | Transfers | between own accounts |

## How it works

1. **Read.** `io_csv.py` sniffs the delimiter, skips account-info preamble lines, finds the header by synonyms ("Posting Date", "Payee", "Withdrawals"...), or infers columns from content when there is no header. It handles a signed amount column, split debit and credit columns, a DR/CR type column, `(12.00)` and `12.00-` negatives, and picks the date format that parses the column (US month-first on ties). `ofx.py` is a small reader for both OFX 1.x SGML (unclosed leaf tags) and OFX 2.x XML; one tokenizer treats an open tag followed by text as a leaf and anything else as an aggregate.
2. **Clean.** `normalize.py` strips POS and card prefixes (`POS DEBIT`, `CHECKCARD 0412`, `PURCHASE AUTHORIZED ON 05/14`, `ACH DEBIT`), processor prefixes (`XX *`), refund markers, masked card suffixes, store numbers, reference ids, phone numbers, dates and the city/state tail, then drops company suffixes and billing filler and title-cases the result. `POS DEBIT 04/12 BRIGHTLINE COFFEE #1042  LAKEVIEW OH XXXX0001 REF#88213345` becomes `Brightline Coffee`.
3. **Rules first.** `rules.py` checks your TOML rules in priority order.
4. **Classifier for the rest.** `features.py` builds two TF-IDF blocks: word tokens from the raw descriptor plus amount, sign and day-of-month tokens, and 3 to 5 character n-grams of the cleaned merchant (so an unseen "Juniper Bakery" still shares "BAKER" with known bakeries). The matrix is a small CSR structure; products use `np.add.reduceat`, so no scipy. `model.py` is multinomial logistic regression with L2, trained by a hand-written L-BFGS (two-loop recursion, Armijo backtracking). A gradient check in the tests compares the analytic gradient to finite differences. The classifier holds out 20% of the training rows and fits a temperature by golden-section search on held-out NLL, so the reported confidence is calibrated.
5. **Recurring charges.** `recurring.py` groups by cleaned merchant and direction, collapses same-day duplicates, and tests weekly, biweekly, monthly and annual cadences on the calendar: monthly charges are matched to an anchor day clamped to each month's length (the 31st becomes Feb 28 or 29, Apr 30), a few days of drift are allowed, one skipped month is tolerated, and an annual Feb 29 charge is expected on Feb 28 in other years. A series counts when 75% of steps fit and 80% of amounts sit within 25% (or $2) of the median.
6. **Review.** `review` sorts the model's decisions by confidence, lowest first (uncertainty sampling). Labels you write back are merged by transaction id when you retrain.
7. **Report.** `report.py` writes one HTML file with inline SVG charts and no external scripts, fonts or images: spend by category per month, net by category, recurring charges, the review queue, and a confusion matrix (from your input's own labels when it has them, otherwise from the model's held-out split).

## Evaluation

Full output: [eval/results.md](eval/results.md), produced by `receipt-cat eval` (seed 7, 36 synthetic months, 2,278 transactions).

**Read this first.** The data is synthetic, and the same author wrote both the generator and the model. Merchant names follow word patterns the features can pick up, so these numbers show the pipeline works end to end. They do not predict accuracy on a real bank feed. The generator adds 2% label noise and a few merchants whose category depends on the purchase (a warehouse club can be supplies, office expense or meals), so 100% is not reachable.

| Split | Model | Accuracy | Macro-F1 | ECE before T | ECE after T |
|---|---|---|---|---|---|
| Random 25% of rows | receipt-cat (numpy L-BFGS) | 95.8% | 0.938 | 0.045 | 0.014 |
| Random 25% of rows | sklearn LogisticRegression, same features | 96.3% | 0.947 | 0.049 | n/a |
| Random 25% of rows | majority class | 19.1% | 0.018 | | |
| 25% of merchants unseen | receipt-cat (numpy L-BFGS) | 76.4% | 0.624 | 0.186 | 0.148 |
| 25% of merchants unseen | sklearn LogisticRegression, same features | 72.3% | 0.618 | 0.151 | n/a |
| 25% of merchants unseen | majority class | 14.1% | 0.015 | | |

- The sklearn row checks the optimizer, not the features: same TF-IDF matrix, same L2 strength. It runs only when scikit-learn is installed; otherwise the table says it was not run. receipt-cat fits on 80% of the training rows (the rest pick the temperature) and sklearn on all of them, so a gap of a few points either way is expected.
- Temperature scaling cut the calibration error (ECE) from 0.045 to 0.014 on seen merchants and from 0.186 to 0.148 on unseen ones.
- Merchants the model has never seen are much harder: accuracy drops about 20 points and macro-F1 to about 0.62. Rules and a few review labels are the fix for a new vendor.

**Active learning.** Start with 20 random labels, add 20 per round, retrain, score on the held-out rows; mean of 3 seeds.

| Labels | Uncertainty sampling | Random sampling |
|---|---|---|
| 20 | 51.7% | 51.7% |
| 60 | 64.7% | 72.0% |
| 100 | 74.3% | 80.5% |
| 140 | 83.3% | 84.2% |
| 200 | 90.9% | 86.1% |
| 260 | 94.8% | 89.8% |
| 400 | 96.0% | 92.7% |

Uncertainty sampling reached 90% accuracy with 200 labels against 280 for random sampling, and 93.8% (full-data accuracy minus 2 points) with 260 labels, which random sampling had not reached at 400. It is worse below about 140 labels: with a tiny model, the least certain rows are the odd ones, and random rows cover the common categories faster. A cold start with a few random labels per category, then uncertainty sampling, would be the practical recipe.

## Tests

```bash
python -m pytest -q
python -m ruff check .
```

77 tests cover CSV dialect and layout detection (preambles, headerless files, split debit/credit, type columns, overrides), the OFX reader (SGML and XML, empty leaves, entities, round trip), merchant normalization cases, rule priority and tie-breaking, a finite-difference gradient check for the logistic regression on dense and sparse inputs, L-BFGS on a quadratic, high accuracy on a separable toy set, temperature recovery, recurring cadence edge cases (month ends, Feb 29, weekend drift, skipped months, unstable amounts), determinism of the generator and of training, model save and load, the report rendering with no external resources, and the whole CLI end to end.

## Limits

- **Synthetic training data.** The shipped evaluation uses statements from this project's own generator. Real descriptors are messier and more varied; expect lower accuracy until the model is trained on your own labeled history.
- **English descriptors and US bank formats.** Prefix lists, state codes and the US month-first date preference assume US exports. CSV amounts with a decimal comma (`1.234,56`) are rejected rather than guessed, so those rows are skipped.
- **Merchant cleaning is heuristic.** Without a separator, a city name is assumed to be one word, so two-word cities can leave a word behind.
- **Not tax advice.** Categories are loosely inspired by Schedule C and are no substitute for a tax professional.

## Related projects

- [bank-rules](https://github.com/chasebuilds/bank-rules): bank feed rule engine with conflict and shadowing lint
- [sales-tax](https://github.com/chasebuilds/sales-tax): sales tax calculator and economic nexus tracker (fictional rate tables)

## License

MIT, see [LICENSE](LICENSE).
