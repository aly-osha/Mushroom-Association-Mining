# Mushroom Characteristic Association Mining

An interactive Streamlit application that explores co-occurrence patterns among categorical mushroom characteristics using a hand-implemented Apriori algorithm.

> **Safety note:** This project is for data-mining education and exploratory analysis only. It does not identify real mushrooms, predict edibility, or determine whether a mushroom is safe to eat.

## Dataset

- Source: [UCI Machine Learning Repository — Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom)
- Records: 8,124
- Original columns: 23 (one class column and 22 categorical characteristics)
- Class labels: edible (`e`) and poisonous (`p`)
- Missing-value marker: `?` (occurs in the stalk-root attribute)

The class column is deliberately excluded from the Apriori transactions. Unknown characteristic values marked `?` are skipped rather than imputed. The constant `veil_type=partial` item is excluded from the mining vocabulary because it occurs in every record and does not provide useful variation for association discovery.

## Project structure

```text
Mushroom-Association-Mining/
├── dataset/
│   ├── agaricus-lepiota.data
│   └── agaricus-lepiota.names
├── outputs/
├── app.py
├── requirements.txt
└── README.md
```

Keep the original dataset files in `dataset/`.

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The application uses Streamlit, pandas, and Plotly. Python's standard library provides the Apriori implementation and bitmask operations.

Run the application:

```powershell
streamlit run app.py
```

## How the application works

1. **Load and inspect data:** Read the 8,124 records and display dataset summaries.
2. **Transaction conversion:** Each record becomes a set of `feature=value` items. The class label is omitted and unknown values are skipped.
3. **Apriori mining:** Create frequent 1-itemsets, join frequent itemsets with a common prefix to generate candidates, prune candidates whose immediate subsets are not frequent, and count candidate support using integer bitmasks.
4. **Rule generation:** Split each frequent itemset into non-empty antecedent and consequent parts and retain rules meeting the minimum confidence threshold.
5. **Explore results:** Browse frequent itemsets, filter and inspect rules, examine visual analytics, and search for selected characteristic combinations.

## Measures

Let `N` be the number of transactions, `A` the antecedent, and `B` the consequent.

- **Support:** `count(A and B) / N`
- **Confidence:** `count(A and B) / count(A)`
- **Lift:** `confidence(A -> B) / support(B)`

Interpretation of lift:

- `Lift > 1`: positive association in this dataset.
- `Lift = 1`: the observed co-occurrence is consistent with independence.
- `Lift < 1`: negative association in this dataset.

These measures describe co-occurrence. They do not establish causation.

## Observed run results

These are results displayed by the application during development on the project owner's machine. Execution time depends on the machine and runtime conditions.

| Minimum support | Minimum confidence | Max itemset length | Frequent itemsets | Rules | Reported Apriori time |
|---:|---:|---:|---:|---:|---:|
| 15% | 60% | 3 | 2,041 | 4,630 | 0.085 sec |
| 5% | 60% | 4 | 37,496 | 135,482 | 0.811 sec |

The combination explorer was also shown finding the selected four-item combination:

- Cap shape: convex
- Cap color: brown
- Odor: none
- Gill size: broad

The dashboard reported 488 matching transactions, equivalent to `488 / 8,124 = 6.0069%`, displayed as **6.01% support**. It displayed the rule `Cap Color: brown + Cap Shape: convex + Gill Size: broad -> Odor: none` with 90.37% confidence and 2.081 lift.

## Validation performed

### 1. Python syntax check

`app.py` passed Python compilation with `py_compile`.

### 2. Apriori comparison against brute-force enumeration

The Apriori function was tested on five deterministic synthetic transaction datasets. For each dataset, all item combinations up to length four were enumerated independently and their support counts were calculated directly. Apriori returned exactly the same frequent itemsets and counts in all five cases.

| Synthetic test | Expected itemsets | Apriori itemsets | Exact match |
|---:|---:|---:|---|
| 1 | 117 | 117 | Yes |
| 2 | 119 | 119 | Yes |
| 3 | 114 | 114 | Yes |
| 4 | 111 | 111 | Yes |
| 5 | 117 | 117 | Yes |

Test settings: 120 transactions per test, 10% minimum support, maximum itemset length four. These synthetic tests validate candidate generation and support counting logic; they are not a replacement for validating a full dataset run.

### 3. Cross-check of exported 15% run

The exported `frequent_itemsets.csv` and `association_rules.csv` from the 15% support, 60% confidence, maximum-length-three run were cross-checked:

- 2,041 frequent-itemset rows; no duplicate itemsets.
- 4,630 rule rows; no duplicate antecedent/consequent pairs.
- For every one of the 4,630 rules, the union itemset existed in the frequent-itemset export.
- All 4,630 rule counts, support values, confidence values, and lift values matched values independently recomputed from the frequent-itemset export, within the displayed CSV rounding precision.
- The 4,072-row filtered export was a subset of the full 4,630-rule export.
- The filtered export displays lift rounded to three decimal places. Eight rows display as `1.000`; their unrounded values are not preserved in that export, so those rows cannot be classified reliably as exactly 1 or slightly above 1 from the CSV alone. The application calculates the strict `Lift > 1` count from its unrounded in-memory values.

### Validation scope

The full 8,124-record application run was executed by the project owner and its displayed results were reviewed. The CSV cross-check above independently validates the exported 15% run's internal metrics. The 5% run totals and the four-characteristic example are recorded from the owner's application output; their full raw-dataset results were not independently regenerated in this validation environment.

## Limitations

- This is descriptive association mining, not a classifier or a predictive model.
- The class label is not included in transactions.
- Missing characteristic values are skipped.
- The algorithm mines only up to the user-selected maximum itemset length (2–4 in the interface).
- The number of frequent itemsets and rules depends on support, confidence, and maximum itemset length.
- Associations are specific to this historical dataset and do not imply causation or real-world mushroom safety.
