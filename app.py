import math
import time
import zlib
from itertools import combinations
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Mushroom Association Mining",
    page_icon="🍄",
    layout="wide",
)

DATASET_PATH = Path("dataset/agaricus-lepiota.data")

COLUMNS = [
    "class", "cap_shape", "cap_surface", "cap_color", "bruises",
    "odor", "gill_attachment", "gill_spacing", "gill_size",
    "gill_color", "stalk_shape", "stalk_root",
    "stalk_surface_above_ring", "stalk_surface_below_ring",
    "stalk_color_above_ring", "stalk_color_below_ring", "veil_type",
    "veil_color", "ring_number", "ring_type", "spore_print_color",
    "population", "habitat",
]

# All 22 descriptive characteristics; the class label is excluded from mining.
CHARACTERISTIC_COLUMNS = [column for column in COLUMNS if column != "class"]

# The interface caps mined itemsets at this length. The explorer uses it to
# explain selections that are longer than the last Apriori run produced.
MAX_LENGTH_OPTIONS = 4


# ==========================================================
# 2. ATTRIBUTE VALUE DESCRIPTIONS
# ==========================================================

VALUE_NAMES = {
    "cap_shape": {
        "b": "bell", "c": "conical", "x": "convex",
        "f": "flat", "k": "knobbed", "s": "sunken",
    },
    "cap_surface": {
        "f": "fibrous", "g": "grooves", "y": "scaly", "s": "smooth",
    },
    "cap_color": {
        "n": "brown", "b": "buff", "c": "cinnamon", "g": "gray",
        "r": "green", "p": "pink", "u": "purple", "e": "red",
        "w": "white", "y": "yellow",
    },
    "bruises": {"t": "bruises", "f": "no-bruises"},
    "odor": {
        "a": "almond", "l": "anise", "c": "creosote", "y": "fishy",
        "f": "foul", "m": "musty", "n": "none", "p": "pungent",
        "s": "spicy",
    },
    "gill_attachment": {
        "a": "attached", "d": "descending", "f": "free", "n": "notched",
    },
    "gill_spacing": {"c": "close", "w": "crowded", "d": "distant"},
    "gill_size": {"b": "broad", "n": "narrow"},
    "gill_color": {
        "k": "black", "n": "brown", "b": "buff", "h": "chocolate",
        "g": "gray", "r": "green", "o": "orange", "p": "pink",
        "u": "purple", "e": "red", "w": "white", "y": "yellow",
    },
    "stalk_shape": {"e": "enlarging", "t": "tapering"},
    "stalk_root": {
        "b": "bulbous", "c": "club", "u": "cup", "e": "equal",
        "z": "rhizomorphs", "r": "rooted",
    },
    "stalk_surface_above_ring": {
        "f": "fibrous", "y": "scaly", "k": "silky", "s": "smooth",
    },
    "stalk_surface_below_ring": {
        "f": "fibrous", "y": "scaly", "k": "silky", "s": "smooth",
    },
    "stalk_color_above_ring": {
        "n": "brown", "b": "buff", "c": "cinnamon", "g": "gray",
        "o": "orange", "p": "pink", "e": "red", "w": "white",
        "y": "yellow",
    },
    "stalk_color_below_ring": {
        "n": "brown", "b": "buff", "c": "cinnamon", "g": "gray",
        "o": "orange", "p": "pink", "e": "red", "w": "white",
        "y": "yellow",
    },
    "veil_type": {"p": "partial", "u": "universal"},
    "veil_color": {"n": "brown", "o": "orange", "w": "white", "y": "yellow"},
    "ring_number": {"n": "none", "o": "one", "t": "two"},
    "ring_type": {
        "c": "cobwebby", "e": "evanescent", "f": "flaring", "l": "large",
        "n": "none", "p": "pendant", "s": "sheathing", "z": "zone",
    },
    "spore_print_color": {
        "k": "black", "n": "brown", "b": "buff", "h": "chocolate",
        "r": "green", "o": "orange", "u": "purple", "w": "white",
        "y": "yellow",
    },
    "population": {
        "a": "abundant", "c": "clustered", "n": "numerous",
        "s": "scattered", "v": "several", "y": "solitary",
    },
    "habitat": {
        "g": "grasses", "l": "leaves", "m": "meadows", "p": "paths",
        "u": "urban", "w": "waste", "d": "woods",
    },
}


def describe_item(item: str) -> str:
    """Convert an encoded feature=value item into a readable label."""
    feature, value = item.split("=", 1)
    readable_value = VALUE_NAMES.get(feature, {}).get(value, value)
    return f"{feature.replace('_', ' ').title()}: {readable_value}"


# ==========================================================
# 3. DATASET LOADING AND TRANSACTION CONVERSION
# ==========================================================

@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATASET_PATH.exists():
        return None

    data = pd.read_csv(
        DATASET_PATH,
        header=None,
        names=COLUMNS,
        dtype=str,
    )

    if data.shape[1] != len(COLUMNS):
        raise ValueError(
            f"Expected {len(COLUMNS)} columns, found {data.shape[1]}."
        )

    return data


@st.cache_data(show_spinner=False)
def create_transactions(data: pd.DataFrame):
    """Create one transaction per record, excluding the class column."""
    features = data.drop(columns=["class"]).replace("?", pd.NA)
    transactions = []

    for row in features.itertuples(index=False, name=None):
        transaction = set()
        for feature, value in zip(features.columns, row):
            if pd.notna(value):
                transaction.add(f"{feature}={value}")
        transactions.append(transaction)

    return transactions


# ==========================================================
# 4. APRIORI ALGORITHM USING INTEGER BITMASKS
# ==========================================================

def run_apriori(transactions, min_support: float, max_length: int):
    """Run Apriori with prefix joins, subset pruning and bitmask support counting."""
    started = time.perf_counter()
    total_transactions = len(transactions)

    if total_transactions == 0:
        raise ValueError("No transactions are available.")
    if not 0 < min_support <= 1:
        raise ValueError("Minimum support must be between 0 and 1.")
    if max_length < 1:
        raise ValueError("Maximum itemset length must be at least 1.")

    min_count = max(
        1,
        math.ceil(min_support * total_transactions - 1e-12),
    )

    # Build a vertical bitmask for each individual item.
    item_masks = {}
    for transaction_id, transaction in enumerate(transactions):
        bit = 1 << transaction_id
        for item in transaction:
            item_masks[item] = item_masks.get(item, 0) | bit

    # Constant items are not useful for association exploration.
    item_masks = {
        item: mask
        for item, mask in item_masks.items()
        if mask.bit_count() < total_transactions
    }

    # Frequent 1-itemsets.
    previous_level = {}
    support_counts = {}
    frequent_records = []

    for item, mask in item_masks.items():
        count = mask.bit_count()
        if count >= min_count:
            itemset = frozenset((item,))
            previous_level[itemset] = mask
            support_counts[itemset] = count

    level = 1

    while previous_level and level <= max_length:
        # Record all frequent itemsets at the current level.
        for itemset, mask in previous_level.items():
            count = mask.bit_count()
            frequent_records.append({
                "Itemset": itemset,
                "Items": " + ".join(sorted(describe_item(x) for x in itemset)),
                "Length": len(itemset),
                "Support": count / total_transactions,
                "Count": count,
            })

        if level == max_length:
            break

        # Prefix-based join: only itemsets sharing the same prefix are joined.
        groups = {}
        for itemset in previous_level:
            ordered = tuple(sorted(itemset))
            groups.setdefault(ordered[:-1], []).append(ordered)

        candidates = set()
        previous_frequents = set(previous_level)

        for group in groups.values():
            group.sort()
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    candidate = frozenset(group[i]) | frozenset(group[j])
                    if len(candidate) != level + 1:
                        continue

                    # Apriori property: all immediate subsets must be frequent.
                    if all(
                        frozenset(subset) in previous_frequents
                        for subset in combinations(sorted(candidate), level)
                    ):
                        candidates.add(candidate)

        # Count candidate support using bitwise intersections.
        next_level = {}
        for candidate in candidates:
            ordered_items = sorted(
                candidate,
                key=lambda item: item_masks[item].bit_count(),
            )
            candidate_mask = item_masks[ordered_items[0]]

            for item in ordered_items[1:]:
                candidate_mask &= item_masks[item]
                if candidate_mask.bit_count() < min_count:
                    break

            count = candidate_mask.bit_count()
            if count >= min_count:
                next_level[candidate] = candidate_mask
                support_counts[candidate] = count

        previous_level = next_level
        level += 1

    frequent_df = pd.DataFrame(frequent_records)
    if not frequent_df.empty:
        frequent_df = frequent_df.sort_values(
            ["Length", "Support"],
            ascending=[True, False],
        ).reset_index(drop=True)

    return (
        frequent_df,
        support_counts,
        total_transactions,
        time.perf_counter() - started,
    )


# ==========================================================
# 5. ASSOCIATION RULE GENERATION
# ==========================================================

def generate_rules(support_counts, total_transactions, min_confidence):
    """Generate rules and calculate support, confidence and lift."""
    rules = []

    for itemset, itemset_count in support_counts.items():
        if len(itemset) < 2:
            continue

        itemset_support = itemset_count / total_transactions

        for size in range(1, len(itemset)):
            for antecedent_tuple in combinations(sorted(itemset), size):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent

                antecedent_count = support_counts.get(antecedent)
                consequent_count = support_counts.get(consequent)

                if not antecedent_count or not consequent_count:
                    continue

                consequent_support = consequent_count / total_transactions
                confidence = itemset_count / antecedent_count
                lift = confidence / consequent_support

                if confidence >= min_confidence:
                    rules.append({
                        "Antecedent": " + ".join(
                            sorted(describe_item(x) for x in antecedent)
                        ),
                        "Consequent": " + ".join(
                            sorted(describe_item(x) for x in consequent)
                        ),
                        "Support": itemset_support,
                        "Confidence": confidence,
                        "Lift": lift,
                        "Count": itemset_count,
                        # Keep the original items for exact combination searches.
                        "_AntecedentItems": antecedent,
                        "_ConsequentItems": consequent,
                        "_AllItems": antecedent | consequent,
                    })

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            ["Lift", "Confidence", "Support"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    return rules_df


# ==========================================================
# 6. DISPLAY HELPERS
# ==========================================================

def format_rule_label(row):
    return f"{row['Antecedent']}  →  {row['Consequent']}"


def _lift_interpretation(lift: float) -> str:
    """Return a dataset-relative interpretation of a lift value."""
    if lift > 1.0005:
        return (
            f"The consequent appears about **{lift:.2f} times as often** as it would "
            "if the antecedent and consequent were independent. This is a positive "
            "association in this dataset."
        )
    if lift < 0.9995:
        return (
            "The consequent appears less often with the antecedent than independence "
            "would suggest. This is a negative association in this dataset."
        )
    return "The observed relationship is approximately what independence would suggest."


def make_rule_explanation(rule, support_counts=None, total_transactions=None):
    """Explain a mined rule using its stored metrics and optional item counts."""
    support_pct = rule["Support"] * 100
    confidence_pct = rule["Confidence"] * 100
    lift = rule["Lift"]

    text = (
        f"In this dataset, **{confidence_pct:.2f}%** of records containing the "
        f"antecedent also contain the consequent. The full itemset (antecedent and "
        f"consequent together) appears in **{support_pct:.2f}%** of all records "
        f"({int(rule['Count']):,} transactions"
    )
    if support_counts is not None and total_transactions is not None:
        text += f" of {int(total_transactions):,}"
    text += ").\n\n"
    text += _lift_interpretation(lift)

    if support_counts is not None and total_transactions is not None:
        antecedent_count = support_counts.get(rule["_AntecedentItems"])
        consequent_count = support_counts.get(rule["_ConsequentItems"])
        if antecedent_count and consequent_count:
            text += (
                f"\n\nFor reference, the antecedent alone appears in "
                f"{int(antecedent_count):,} transactions and the consequent alone "
                f"in {int(consequent_count):,} transactions."
            )
    return text


def rules_containing(rules_df: pd.DataFrame, query_items: frozenset) -> pd.DataFrame:
    """Return rules whose antecedent and consequent together cover the query."""
    if rules_df.empty:
        return rules_df

    if "_AllItems" in rules_df.columns:
        all_items = rules_df["_AllItems"]
    else:
        all_items = [
            antecedent | consequent
            for antecedent, consequent in zip(
                rules_df["_AntecedentItems"], rules_df["_ConsequentItems"]
            )
        ]

    keep = [query_items.issubset(item) for item in all_items]
    return rules_df.loc[keep].copy()


def combination_limit_issues(
    query_items: frozenset,
    matching_count: int,
    total_transactions: int,
    min_support_used: float,
    max_length_used: int,
):
    """Explain why mined itemsets cannot contain the complete selection."""
    if total_transactions <= 0:
        return ["The dataset contains no transactions, so no pattern can be mined."]

    issues = []
    min_count = max(1, math.ceil(min_support_used * total_transactions - 1e-12))

    if len(query_items) > max_length_used:
        issues.append(
            f"The selection has {len(query_items)} characteristics, but the last Apriori "
            f"run mined itemsets only up to length {max_length_used}. An itemset containing "
            f"all {len(query_items)} selected characteristics must be at least that long. "
            f"Set the maximum itemset length to at least {len(query_items)} and run Apriori again."
        )
        if len(query_items) > MAX_LENGTH_OPTIONS:
            issues[-1] += (
                f" The interface caps mining at length {MAX_LENGTH_OPTIONS}, so remove one "
                "or more characteristics to explore mined itemsets and rules."
            )

    if matching_count == 0:
        issues.append(
            "No dataset record contains the complete selection, so no support threshold "
            "can make Apriori find it. Try removing or changing one of the selected values."
        )
    elif matching_count < min_count:
        observed = matching_count / total_transactions
        issues.append(
            f"The combination occurs in {matching_count:,} of {total_transactions:,} "
            f"transactions ({observed:.2%}), below the {min_support_used:.0%} minimum support "
            f"used in the last run (at least {min_count:,} transactions). Any itemset containing "
            f"the combination would be no more frequent, so Apriori did not mine one. Lower the "
            f"minimum support to about {observed:.2%} or less and run Apriori again."
        )

    return issues


def make_combination_rule_explanation(
    rule,
    query_items,
    support_counts,
    total_transactions,
    matching_count,
    observed_support,
):
    """Explain a combination rule, including how the selection is split across it."""
    antecedent_items = rule["_AntecedentItems"]
    consequent_items = rule["_ConsequentItems"]
    antecedent_count = int(support_counts.get(antecedent_items, 0))
    consequent_count = int(support_counts.get(consequent_items, 0))
    rule_count = int(rule["Count"])
    support_pct = float(rule["Support"]) * 100
    confidence_pct = float(rule["Confidence"]) * 100
    lift = float(rule["Lift"])

    selected_in_antecedent = sorted(
        describe_item(item) for item in query_items & antecedent_items
    )
    selected_in_consequent = sorted(
        describe_item(item) for item in query_items & consequent_items
    )
    extra_items = sorted(
        describe_item(item)
        for item in (antecedent_items | consequent_items) - query_items
    )

    parts = [
        "**Antecedent (the conditions):** "
        f"{rule['Antecedent']}  \n"
        f"This is the set of characteristics that must be present. "
        f"{antecedent_count:,} transactions contain the antecedent.",
        "**Consequent (the outcome):** "
        f"{rule['Consequent']}  \n"
        f"This is the characteristic that co-occurs with the antecedent. "
        f"{consequent_count:,} transactions contain the consequent.",
        f"**Confidence:** {confidence_pct:.2f}% of transactions containing the antecedent "
        f"also contain the consequent (rule count / antecedent count).",
        f"**Support:** the full rule itemset occurs in {rule_count:,} transactions, or "
        f"{support_pct:.2f}% of the {total_transactions:,} dataset transactions.",
        f"**Lift:** {lift:.3f}. {_lift_interpretation(lift)}",
        "**Your selected combination:** "
        f"{' + '.join(sorted(describe_item(item) for item in query_items))} occurs in "
        f"{matching_count:,} transactions ({observed_support * 100:.2f}%). This rule contains "
        f"the complete combination. The selected items are split: "
        f"antecedent: {' + '.join(selected_in_antecedent) or 'none'}; "
        f"consequent: {' + '.join(selected_in_consequent) or 'none'}.",
    ]
    if extra_items:
        parts.append(
            "This rule also includes characteristics outside your selection: "
            + " + ".join(extra_items)
            + "."
        )
    return "\n\n".join(parts)


# ==========================================================
# 7. APPLICATION HEADER AND DATASET
# ==========================================================

st.title("🍄 Mushroom Characteristic Association Mining")
st.markdown(
    "Discover frequent combinations and association rules among mushroom "
    "characteristics using an Apriori implementation."
)
st.caption("Dataset: UCI Mushroom | Algorithm: Apriori | Records: 8,124")
st.caption(
    "This application explores historical mushroom characteristic co-occurrence patterns. "
    "It does not identify mushrooms or determine whether they are safe to eat."
)

try:
    data = load_dataset()
except Exception as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()

if data is None:
    st.error(
        "Dataset not found. Place `agaricus-lepiota.data` inside the `dataset` folder."
    )
    st.stop()


# ==========================================================
# 8. SIDEBAR MINING CONFIGURATION
# ==========================================================

st.sidebar.title("⚙️ Mining Configuration")

min_support = st.sidebar.slider(
    "Minimum Support (%)",
    min_value=1,
    max_value=50,
    value=15,
    step=1,
) / 100

min_confidence = st.sidebar.slider(
    "Minimum Confidence (%)",
    min_value=10,
    max_value=100,
    value=60,
    step=5,
) / 100

max_length = st.sidebar.slider(
    "Maximum Itemset Length",
    min_value=2,
    max_value=MAX_LENGTH_OPTIONS,
    value=4,
    step=1,
)

st.sidebar.divider()
st.sidebar.info(
    "Higher support thresholds reduce the number of frequent patterns. "
    "Higher confidence thresholds produce fewer rules. Longer itemsets "
    "require more candidate generation."
)


# ==========================================================
# 9. DATASET OVERVIEW
# ==========================================================

st.header("📊 Dataset Overview")
missing_values = int((data == "?").sum().sum())
class_counts = data["class"].value_counts()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Records", f"{len(data):,}")
c2.metric("Characteristics", "22")
c3.metric("Total Columns", "23")
c4.metric("Missing Markers", f"{missing_values:,}")

with st.expander("View Dataset Preview"):
    st.dataframe(data.head(20), width="stretch", hide_index=True)

class_chart = pd.DataFrame({
    "Class": ["Edible (e)", "Poisonous (p)"],
    "Count": [class_counts.get("e", 0), class_counts.get("p", 0)],
})
fig_class = px.bar(
    class_chart,
    x="Class",
    y="Count",
    text="Count",
    title="Dataset Class Distribution",
)
fig_class.update_layout(xaxis_title="Mushroom Class", yaxis_title="Number of Records")
st.plotly_chart(fig_class, width="stretch")

st.info(
    "The class column is excluded from association mining. This application "
    "explores characteristic co-occurrences; it is not a mushroom identification "
    "or food-safety tool."
)


# ==========================================================
# 10. RUN APRIORI
# ==========================================================

st.divider()
st.header("🧠 Apriori Association Mining")
st.write("Configure the thresholds in the sidebar, then execute the algorithm.")
st.caption("The result tabs appear after a successful Apriori run.")

if st.button("🚀 Run Apriori Algorithm", type="primary"):
    try:
        with st.spinner("Converting records into transactions..."):
            transactions = create_transactions(data)

        with st.spinner("Generating frequent itemsets using Apriori..."):
            frequent_df, support_counts, total, execution_time = run_apriori(
                transactions,
                min_support,
                max_length,
            )

        with st.spinner("Generating association rules..."):
            rules_df = generate_rules(
                support_counts,
                total,
                min_confidence,
            )

        st.session_state["frequent_df"] = frequent_df
        st.session_state["rules_df"] = rules_df
        st.session_state["support_counts"] = support_counts
        st.session_state["transactions_count"] = total
        st.session_state["execution_time"] = execution_time
        st.session_state["min_support_used"] = min_support
        st.session_state["min_confidence_used"] = min_confidence
        st.session_state["max_length_used"] = max_length

        st.success("Apriori mining completed successfully!")
        st.toast("Association mining completed!", icon="🍄")

    except Exception as exc:
        st.error(f"Apriori execution failed: {exc}")
        st.exception(exc)


# ==========================================================
# 11. MINING RESULTS
# ==========================================================

if "frequent_df" in st.session_state:
    frequent_df = st.session_state["frequent_df"]
    rules_df = st.session_state["rules_df"]

    st.divider()
    st.header("📈 Mining Results")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Frequent Itemsets", f"{len(frequent_df):,}")
    r2.metric("Association Rules", f"{len(rules_df):,}")
    r3.metric("Transactions", f"{st.session_state['transactions_count']:,}")
    r4.metric("Apriori Execution", f"{st.session_state['execution_time']:.3f} sec")

    st.caption(
        "Run configuration: "
        f"Support {st.session_state['min_support_used']:.0%} | "
        f"Confidence {st.session_state['min_confidence_used']:.0%} | "
        f"Maximum itemset length {st.session_state['max_length_used']}"
    )
    st.caption(
        "Results reflect the last Apriori run. Change the sidebar thresholds and run again to re-mine."
    )

    tab_itemsets, tab_rules, tab_combinations, tab_visuals = st.tabs([
        "Frequent Itemsets",
        "Association Rule Explorer",
        "Characteristic Combination Explorer",
        "Visual Analytics",
    ])

    # ------------------------------------------------------
    # TAB 1: FREQUENT ITEMSETS
    # ------------------------------------------------------
    with tab_itemsets:
        st.subheader("Frequent Itemsets")

        if frequent_df.empty:
            st.warning("No frequent itemsets found. Try lowering minimum support.")
        else:
            display_frequent = frequent_df.drop(columns=["Itemset"]).copy()
            display_frequent["Support (%)"] = (display_frequent["Support"] * 100).round(2)
            display_frequent = display_frequent[
                ["Items", "Length", "Support (%)", "Count"]
            ]

            st.dataframe(display_frequent, width="stretch", hide_index=True)
            st.download_button(
                "📥 Download Frequent Itemsets CSV",
                data=display_frequent.to_csv(index=False).encode("utf-8"),
                file_name="frequent_itemsets.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------
    # TAB 2: INTERACTIVE ASSOCIATION RULE EXPLORER
    # ------------------------------------------------------
    with tab_rules:
        st.subheader("🔎 Explore Discovered Association Rules")
        st.write(
            "Filter, search, sort and inspect the relationships discovered by Apriori."
        )

        if rules_df.empty:
            st.warning(
                "No association rules were generated. Try lowering minimum support "
                "or minimum confidence and run Apriori again."
            )
        else:
            # Filter controls.
            filter_col1, filter_col2 = st.columns([2, 1])
            with filter_col1:
                search_text = st.text_input(
                    "Search characteristics or rules",
                    placeholder="Example: ring type, chocolate, silky, odor...",
                    help="Searches both the antecedent and consequent of each rule.",
                ).strip().casefold()
            with filter_col2:
                sort_by = st.selectbox(
                    "Sort rules by",
                    ["Lift", "Confidence", "Support", "Count"],
                    index=0,
                )

            f1, f2, f3 = st.columns(3)
            with f1:
                min_rule_conf = st.slider(
                    "Minimum rule confidence (%)",
                    min_value=0,
                    max_value=100,
                    value=int(round(st.session_state["min_confidence_used"] * 100)),
                    step=5,
                )
            with f2:
                min_rule_support = st.slider(
                    "Minimum rule support (%)",
                    min_value=0,
                    max_value=100,
                    value=0,
                    step=1,
                )
            with f3:
                max_lift = max(2.0, math.ceil(float(rules_df["Lift"].max()) * 10) / 10)
                min_rule_lift = st.slider(
                    "Minimum lift",
                    min_value=0.0,
                    max_value=float(max_lift),
                    value=1.0,
                    step=0.05,
                )

            sort_descending = st.radio(
                "Order",
                ["Highest first", "Lowest first"],
                horizontal=True,
                index=0,
            )

            filtered_rules = rules_df.copy()
            filtered_rules = filtered_rules[
                (filtered_rules["Confidence"] >= min_rule_conf / 100)
                & (filtered_rules["Support"] >= min_rule_support / 100)
                & (filtered_rules["Lift"] >= min_rule_lift)
            ]

            if search_text:
                searchable = (
                    filtered_rules["Antecedent"].str.casefold()
                    + " "
                    + filtered_rules["Consequent"].str.casefold()
                )
                filtered_rules = filtered_rules[searchable.str.contains(search_text, na=False)]

            filtered_rules = filtered_rules.sort_values(
                sort_by,
                ascending=(sort_descending == "Lowest first"),
            ).reset_index(drop=True)

            summary1, summary2, summary3 = st.columns(3)
            summary1.metric("Matching Rules", f"{len(filtered_rules):,}")
            summary2.metric(
                "Rules with Lift > 1",
                f"{int((filtered_rules['Lift'] > 1).sum()):,}",
            )
            summary3.metric(
                "Highest Matching Lift",
                f"{filtered_rules['Lift'].max():.3f}" if not filtered_rules.empty else "N/A",
            )

            if filtered_rules.empty:
                st.warning("No rules match these filters. Relax one or more filters.")
            else:
                st.markdown("#### Filtered rules")
                display_rules = filtered_rules.copy()
                display_rules["Support (%)"] = (display_rules["Support"] * 100).round(2)
                display_rules["Confidence (%)"] = (display_rules["Confidence"] * 100).round(2)
                display_rules["Lift"] = display_rules["Lift"].round(3)
                display_rules = display_rules[
                    [
                        "Antecedent", "Consequent", "Support (%)",
                        "Confidence (%)", "Lift", "Count",
                    ]
                ]

                max_rows = min(500, len(display_rules))
                rows_to_show = st.slider(
                    "Number of rows to display",
                    min_value=10,
                    max_value=max(10, max_rows),
                    value=min(100, max(10, max_rows)),
                    step=10,
                )

                st.dataframe(
                    display_rules.head(rows_to_show),
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "📥 Download Filtered Rules CSV",
                    data=display_rules.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_association_rules.csv",
                    mime="text/csv",
                )

                # Inspect one selected rule and explain its metrics.
                st.divider()
                st.markdown("#### Rule Inspector")
                selected_position = st.selectbox(
                    "Choose a rule to inspect",
                    options=list(range(len(filtered_rules))),
                    format_func=lambda idx: format_rule_label(filtered_rules.iloc[idx]),
                )
                selected_rule = filtered_rules.iloc[selected_position]

                st.markdown(
                    f"**{selected_rule['Antecedent']}**  →  "
                    f"**{selected_rule['Consequent']}**"
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Support", f"{selected_rule['Support'] * 100:.2f}%")
                m2.metric("Confidence", f"{selected_rule['Confidence'] * 100:.2f}%")
                m3.metric("Lift", f"{selected_rule['Lift']:.3f}")
                m4.metric("Transaction Count", f"{int(selected_rule['Count']):,}")

                with st.container(border=True):
                    st.markdown("**What this rule means**")
                    st.markdown(
                        make_rule_explanation(
                            selected_rule,
                            st.session_state["support_counts"],
                            st.session_state["transactions_count"],
                        )
                    )

                st.caption(
                    "Interpretation is limited to co-occurrence in this dataset. "
                    "Association does not establish causation or real-world safety."
                )

                # Top 10 rules among the currently filtered results.
                st.divider()
                st.markdown("#### Top 10 rules in this filtered view")
                top10 = filtered_rules.nlargest(10, "Lift").copy()
                top10["Rule"] = top10.apply(format_rule_label, axis=1)
                top10_display = top10[
                    ["Rule", "Support", "Confidence", "Lift", "Count"]
                ].copy()
                top10_display["Support (%)"] = (top10_display.pop("Support") * 100).round(2)
                top10_display["Confidence (%)"] = (top10_display.pop("Confidence") * 100).round(2)
                top10_display["Lift"] = top10_display["Lift"].round(3)
                st.dataframe(top10_display, width="stretch", hide_index=True)

    # ------------------------------------------------------
    # TAB 3: CHARACTERISTIC COMBINATION EXPLORER
    # ------------------------------------------------------
    with tab_combinations:
        st.subheader("🧩 Find Patterns for a Combination of Characteristics")
        st.write(
            "Choose two or more characteristics and one observed value for each, "
            "then submit the form. The explorer counts the matching transactions "
            "directly from the dataset and finds the mined frequent itemsets and "
            "association rules that contain the complete selection."
        )
        st.info(
            "This application explores historical mushroom characteristic co-occurrence "
            "patterns. It does not identify mushrooms or determine whether they are safe to eat."
        )

        selectable_features = [
            feature
            for feature in CHARACTERISTIC_COLUMNS
            if data[feature].replace("?", pd.NA).nunique(dropna=True) > 1
        ]

        def feature_label(feature):
            return feature.replace("_", " ").title()

        def clear_combination_query():
            """Drop the stored query when the characteristic selection changes."""
            st.session_state.pop("combination_query", None)

        def reset_combination():
            """Clear every combination control and any stored result."""
            st.session_state.pop("combination_query", None)
            st.session_state["combination_feature_selection"] = []
            for key in list(st.session_state.keys()):
                if key.startswith("combination_value_"):
                    del st.session_state[key]

        control_col, reset_col = st.columns([4, 1])
        with control_col:
            selected_features = st.multiselect(
                "Choose characteristics to combine",
                options=selectable_features,
                format_func=feature_label,
                placeholder="Select characteristics, for example cap shape, odor and gill size...",
                help="Choose at least two characteristics. Each characteristic can be selected only once.",
                key="combination_feature_selection",
                on_change=clear_combination_query,
            )
        with reset_col:
            st.button(
                "🧹 Clear",
                use_container_width=True,
                on_click=reset_combination,
                help="Remove every selected characteristic, value and stored result.",
            )

        if len(selected_features) > 6:
            st.warning(
                "You selected more than six characteristics. This is allowed, but such a "
                "specific combination may occur infrequently and may exceed the mined "
                "maximum itemset length."
            )

        if len(selected_features) < 2:
            st.caption(
                "Select at least two characteristics to configure a combination search. "
                "Use the × button in the selection box to remove a characteristic."
            )
        else:
            with st.form("characteristic_combination_form"):
                st.markdown("#### Choose one observed value for each characteristic")
                value_columns = st.columns(2)
                chosen_values = {}

                for index, feature in enumerate(selected_features):
                    observed_values = sorted(
                        value
                        for value in data[feature].dropna().unique().tolist()
                        if value != "?"
                    )

                    def value_label(value, current_feature=feature):
                        readable = VALUE_NAMES.get(current_feature, {}).get(value, value)
                        return readable.replace("-", " ").title()

                    with value_columns[index % 2]:
                        chosen = st.selectbox(
                            feature_label(feature),
                            options=[None] + observed_values,
                            format_func=lambda value, formatter=value_label: (
                                "Choose a value..." if value is None else formatter(value)
                            ),
                            key=f"combination_value_{feature}",
                        )

                    if chosen is not None:
                        chosen_values[feature] = chosen

                submitted = st.form_submit_button(
                    "🔎 Find matching patterns",
                    type="primary",
                )

            if submitted:
                missing_features = [
                    feature for feature in selected_features if feature not in chosen_values
                ]
                if missing_features:
                    st.warning(
                        "Choose a value for: "
                        + ", ".join(feature_label(feature) for feature in missing_features)
                        + ". A combination needs a complete value for every selected characteristic."
                    )
                    st.session_state.pop("combination_query", None)
                else:
                    query_items = frozenset(
                        f"{feature}={value}" for feature, value in chosen_values.items()
                    )
                    st.session_state["combination_query"] = query_items

            query_items = st.session_state.get("combination_query")

            if query_items:
                st.divider()
                st.markdown("#### Last submitted combination")
                st.write(" + ".join(sorted(describe_item(item) for item in query_items)))
                st.caption(
                    "Results correspond to the combination submitted above. Change a "
                    "characteristic or value and submit again to update them."
                )

                # Each dataset row is one transaction. The class label is not part
                # of the mining vocabulary, so this mask matches the transaction
                # representation used by Apriori. The direct count stays useful
                # even when the combination exceeds the mined itemset limit.
                mask = pd.Series(True, index=data.index)
                for item in query_items:
                    feature, value = item.split("=", 1)
                    mask &= data[feature] == value
                matching_rows = data.loc[mask, CHARACTERISTIC_COLUMNS]
                matching_transaction_count = len(matching_rows)
                total_transactions = len(data)
                observed_support = matching_transaction_count / total_transactions

                matching_itemsets = frequent_df[
                    frequent_df["Itemset"].apply(
                        lambda itemset: query_items.issubset(itemset)
                    )
                ].copy()
                if not matching_itemsets.empty:
                    matching_itemsets = matching_itemsets.sort_values(
                        ["Support", "Length"], ascending=[False, True]
                    ).reset_index(drop=True)

                if rules_df.empty:
                    matching_rules = pd.DataFrame()
                else:
                    matching_rules = rules_containing(rules_df, query_items)
                    matching_rules = matching_rules.sort_values(
                        ["Lift", "Confidence", "Support"],
                        ascending=[False, False, False],
                    ).reset_index(drop=True)

                st.markdown("##### Matching transaction analysis")
                result_a, result_b, result_c = st.columns(3)
                result_a.metric(
                    "Matching transactions",
                    f"{matching_transaction_count:,}",
                    help="One dataset row is one transaction.",
                )
                result_b.metric(
                    "Matching records",
                    f"{matching_transaction_count:,}",
                    help="Each matching transaction corresponds to one dataset record.",
                )
                result_c.metric(
                    "Dataset transactions",
                    f"{total_transactions:,}",
                    help="All records in the preprocessed dataset.",
                )

                result_d, result_e, result_f = st.columns(3)
                result_d.metric(
                    "Observed support",
                    f"{observed_support * 100:.2f}%",
                    help=f"({matching_transaction_count:,} / {total_transactions:,}) × 100",
                )
                result_e.metric(
                    "Matching frequent itemsets",
                    f"{len(matching_itemsets):,}",
                )
                result_f.metric(
                    "Matching association rules",
                    f"{len(matching_rules):,}",
                )

                limit_issues = combination_limit_issues(
                    query_items,
                    matching_transaction_count,
                    total_transactions,
                    st.session_state["min_support_used"],
                    st.session_state["max_length_used"],
                )
                if limit_issues:
                    st.warning(
                        "The mined itemsets and rules cannot contain the complete "
                        "selection because:\n\n"
                        + "\n\n".join(f"- {issue}" for issue in limit_issues)
                    )
                    if (
                        len(query_items) > st.session_state["max_length_used"]
                        and len(query_items) <= MAX_LENGTH_OPTIONS
                        and max_length >= len(query_items)
                    ):
                        st.caption(
                            "The rerun keeps the current minimum support and confidence "
                            "settings and only raises the maximum itemset length."
                        )
                        if st.button(
                            f"🚀 Rerun Apriori with maximum itemset length {len(query_items)}",
                            key="rerun_longer_itemsets",
                            use_container_width=True,
                        ):
                            with st.spinner("Rerunning Apriori with the longer itemset limit..."):
                                transactions = create_transactions(data)
                                new_frequent, new_counts, new_total, new_elapsed = run_apriori(
                                    transactions, min_support, len(query_items)
                                )
                                new_rules = generate_rules(new_counts, new_total, min_confidence)
                            st.session_state["frequent_df"] = new_frequent
                            st.session_state["rules_df"] = new_rules
                            st.session_state["support_counts"] = new_counts
                            st.session_state["transactions_count"] = new_total
                            st.session_state["execution_time"] = new_elapsed
                            st.session_state["min_support_used"] = min_support
                            st.session_state["min_confidence_used"] = min_confidence
                            st.session_state["max_length_used"] = len(query_items)
                            st.rerun()

                with st.expander(
                    f"View matching transactions ({matching_transaction_count:,} records)"
                ):
                    if matching_transaction_count == 0:
                        st.info(
                            "No dataset record contains the complete selected combination. "
                            "Try removing or changing one of the selected values."
                        )
                    else:
                        st.caption(
                            f"Showing the first {min(500, matching_transaction_count):,} of "
                            f"{matching_transaction_count:,} matching records. The class label "
                            "is excluded from this analysis."
                        )
                        st.dataframe(
                            matching_rows.head(500),
                            width="stretch",
                            hide_index=True,
                        )
                        st.download_button(
                            "📥 Download all matching transactions (CSV)",
                            data=matching_rows.to_csv(index=False).encode("utf-8"),
                            file_name="matching_transactions.csv",
                            mime="text/csv",
                            key="download_matching_transactions",
                        )

                st.markdown("#### Frequent itemsets containing your complete selection")
                if matching_itemsets.empty:
                    if limit_issues:
                        st.info(
                            "No mined frequent itemset contains the complete selection. "
                            "See the limitation note above for the exact reason."
                        )
                    else:
                        st.warning(
                            "No mined frequent itemset contains the complete selection at the "
                            "current support threshold and maximum itemset length. Try lowering "
                            "the minimum support, increasing the maximum itemset length, or "
                            "using a smaller combination."
                        )
                else:
                    st.caption(
                        f"{len(matching_itemsets):,} mined itemset(s) contain all "
                        f"{len(query_items)} selected characteristics."
                    )
                    itemset_display = matching_itemsets[
                        ["Items", "Length", "Support", "Count"]
                    ].copy()
                    itemset_display["Support (%)"] = (
                        itemset_display.pop("Support") * 100
                    ).round(2)
                    itemset_display = itemset_display.rename(columns={"Items": "Itemset"})
                    itemset_display = itemset_display[
                        ["Itemset", "Length", "Support (%)", "Count"]
                    ]
                    st.dataframe(itemset_display, width="stretch", hide_index=True)
                    st.download_button(
                        f"📥 Download {len(matching_itemsets):,} matching frequent itemsets (CSV)",
                        data=itemset_display.to_csv(index=False).encode("utf-8"),
                        file_name="matching_frequent_itemsets.csv",
                        mime="text/csv",
                        key="download_matching_itemsets",
                    )

                st.markdown("#### Association rules containing your complete selection")
                if matching_rules.empty:
                    if limit_issues:
                        st.info(
                            "No generated association rule contains the complete selection. "
                            "See the limitation note above for the exact reason."
                        )
                    elif not matching_itemsets.empty:
                        st.warning(
                            f"The combination appears in {len(matching_itemsets):,} frequent "
                            f"itemset(s), but no rule containing the full combination reaches "
                            f"the {st.session_state['min_confidence_used']:.0%} confidence "
                            "threshold used in the last run. Lower the minimum confidence and "
                            "run Apriori again to reveal such rules."
                        )
                    else:
                        st.info(
                            "No generated association rule contains the complete selection. "
                            "Try a smaller combination or lower the mining thresholds, then run "
                            "Apriori again."
                        )
                else:
                    st.caption(
                        f"{len(matching_rules):,} rule(s) contain all {len(query_items)} "
                        "selected characteristics. The table shows the top 100 by lift; the "
                        "inspector and the CSV include every match."
                    )
                    rule_display = matching_rules[
                        ["Antecedent", "Consequent", "Support", "Confidence", "Lift", "Count"]
                    ].copy()
                    rule_display["Support (%)"] = (rule_display.pop("Support") * 100).round(2)
                    rule_display["Confidence (%)"] = (
                        rule_display.pop("Confidence") * 100
                    ).round(2)
                    rule_display["Lift"] = rule_display["Lift"].round(3)
                    rule_display = rule_display[
                        [
                            "Antecedent",
                            "Consequent",
                            "Support (%)",
                            "Confidence (%)",
                            "Lift",
                            "Count",
                        ]
                    ]
                    st.dataframe(rule_display.head(100), width="stretch", hide_index=True)
                    if len(rule_display) > 100:
                        st.caption(
                            f"Showing the top 100 of {len(rule_display):,} matching rules. "
                            "Download the CSV to inspect all matches."
                        )
                    st.download_button(
                        f"📥 Download {len(matching_rules):,} matching association rules (CSV)",
                        data=rule_display.to_csv(index=False).encode("utf-8"),
                        file_name="matching_association_rules.csv",
                        mime="text/csv",
                        key="download_matching_rules",
                    )

                    st.markdown("#### Inspect a matching rule")
                    query_fingerprint = zlib.crc32(
                        "|".join(sorted(query_items)).encode("utf-8")
                    )
                    selected_match_position = st.selectbox(
                        "Choose a matching rule",
                        options=list(range(len(matching_rules))),
                        format_func=lambda idx: format_rule_label(matching_rules.iloc[idx]),
                        key=f"combination_rule_inspector_{query_fingerprint}",
                    )
                    selected_match = matching_rules.iloc[selected_match_position]
                    st.markdown(
                        f"**{selected_match['Antecedent']}**  →  "
                        f"**{selected_match['Consequent']}**"
                    )
                    inspector_a, inspector_b, inspector_c, inspector_d = st.columns(4)
                    inspector_a.metric(
                        "Support", f"{selected_match['Support'] * 100:.2f}%"
                    )
                    inspector_b.metric(
                        "Confidence", f"{selected_match['Confidence'] * 100:.2f}%"
                    )
                    inspector_c.metric("Lift", f"{selected_match['Lift']:.3f}")
                    inspector_d.metric(
                        "Transaction count", f"{int(selected_match['Count']):,}"
                    )
                    with st.container(border=True):
                        st.markdown("**Rule interpretation**")
                        st.markdown(
                            make_combination_rule_explanation(
                                selected_match,
                                query_items,
                                st.session_state["support_counts"],
                                total_transactions,
                                matching_transaction_count,
                                observed_support,
                            )
                        )

                st.caption(
                    "The direct transaction count measures how often all selected values occur "
                    "together. Matching rules are descriptive associations only; they do not "
                    "predict edibility, establish causation, or provide safety guidance."
                )


    # ------------------------------------------------------
    # TAB 4: VISUAL ANALYTICS
    # ------------------------------------------------------
    with tab_visuals:
        st.subheader("Visual Analytics")

        if not frequent_df.empty:
            length_counts = (
                frequent_df["Length"]
                .value_counts()
                .sort_index()
                .rename_axis("Itemset Length")
                .reset_index(name="Number of Itemsets")
            )
            fig1 = px.bar(
                length_counts,
                x="Itemset Length",
                y="Number of Itemsets",
                text="Number of Itemsets",
                title="Frequent Itemsets by Length",
            )
            st.plotly_chart(fig1, width="stretch")

            top_items = frequent_df.nlargest(15, "Support").copy()
            fig2 = px.bar(
                top_items,
                x="Support",
                y="Items",
                orientation="h",
                title="Top 15 Frequent Itemsets by Support",
                labels={"Support": "Support (proportion)", "Items": "Itemset"},
            )
            fig2.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig2, width="stretch")

        if not rules_df.empty:
            st.markdown("#### Association Rule Strength")
            plot_rules = rules_df.copy()
            plot_rules["Rule"] = plot_rules.apply(format_rule_label, axis=1)
            fig3 = px.scatter(
                plot_rules,
                x="Confidence",
                y="Lift",
                size="Count",
                color="Support",
                hover_name="Rule",
                title="Association Rules: Confidence vs Lift",
                labels={
                    "Confidence": "Confidence (proportion)",
                    "Lift": "Lift",
                    "Support": "Support (proportion)",
                },
            )
            st.plotly_chart(fig3, width="stretch")
        elif frequent_df.empty:
            st.info("Run Apriori to generate visual analytics.")


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()
st.caption(
    "Mushroom Characteristic Association Mining | "
    "Apriori Algorithm | Educational and Research Use"
)
