"""Demonstrate synthetic company-name cleaning and candidate matching."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path

import pandas as pd
from wordfreq import top_n_list


# All cutoffs below are illustrative. Review sensitivity results before use.
DATA_PATH = Path(__file__).parent / "data" / "synthetic_company_name_pairs_50.csv"
WORDLIST_SIZE = 50_000  # Compare alternative sizes in a substantive application.
MIN_FIRM_PREVALENCE = 0.02  # Vary in the sensitivity check below.
GENERIC_SHARE_THRESHOLD = 0.70  # Descriptive label cutoff; vary and review.
JACCARD_THRESHOLD = 0.70  # Vary in the sensitivity check below.
CHARACTER_THRESHOLD = 90  # Vary in the sensitivity check below.

# Small illustrative examples of manually reviewed restricted words.
MANUAL_RESTRICTED_EXAMPLES = {"comercializadora", "distribuidora"}

# Suffix patterns are seeded from observed legal forms; unseen forms need review.
LEGAL_SUFFIX_PATTERNS = [
    ("S DE RL DE CV", re.compile(r"(?:^|\s)S DE RL DE CV$")),
    ("SA DE CV", re.compile(r"(?:^|\s)SA DE CV$")),
    ("S DE RL", re.compile(r"(?:^|\s)S DE RL$")),
    ("LLC", re.compile(r"(?:^|\s)LLC$")),
    ("INCORPORATED", re.compile(r"(?:^|\s)INCORPORATED$")),
    ("INC", re.compile(r"(?:^|\s)INC$")),
    ("LIMITED", re.compile(r"(?:^|\s)LIMITED$")),
    ("LTD", re.compile(r"(?:^|\s)LTD$")),
    ("CORPORATION", re.compile(r"(?:^|\s)CORPORATION$")),
    ("CORP", re.compile(r"(?:^|\s)CORP$")),
    ("COMPANY", re.compile(r"(?:^|\s)COMPANY$")),
    ("CO", re.compile(r"(?:^|\s)CO$")),
    ("GMBH", re.compile(r"(?:^|\s)GMBH$")),
    ("PLC", re.compile(r"(?:^|\s)PLC$")),
]
CONNECTOR_TOKENS = {"and", "the", "de", "del", "y"}


def ascii_text(value: str) -> str:
    """Remove accents and standardize punctuation and whitespace."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace(".", "")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_dictionary_word(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", ascii_text(word).lower())


def load_common_words() -> set[str]:
    """Load English and Spanish high-frequency vocabulary with wordfreq."""
    words = top_n_list("en", WORDLIST_SIZE) + top_n_list("es", WORDLIST_SIZE)
    return {normalize_dictionary_word(word) for word in words}


def clean_name(name: str) -> tuple[str, str | None, str | None]:
    """Remove a recognized legal suffix and normalize the remaining name."""
    text = ascii_text(name).upper()
    suffix_name = None
    observed_suffix = None

    for label, pattern in LEGAL_SUFFIX_PATTERNS:
        match = pattern.search(text)
        if match:
            suffix_name = label
            observed_suffix = match.group().strip()
            text = pattern.sub("", text).strip()
            break

    tokens = [
        token.lower()
        for token in text.split()
        if token.lower() not in CONNECTOR_TOKENS
    ]
    return " ".join(tokens), suffix_name, observed_suffix


def build_restricted_words(
    firm_names: set[str],
    common_words: set[str],
    min_prevalence: float,
) -> tuple[set[str], Counter[str]]:
    """Select common words that recur across unique cleaned firm names."""
    document_frequency: Counter[str] = Counter()
    for name in firm_names:
        document_frequency.update(set(name.split()))

    prevalence_words = {
        token
        for token, count in document_frequency.items()
        if token in common_words and count / len(firm_names) >= min_prevalence
    }
    manual_words = MANUAL_RESTRICTED_EXAMPLES & set(document_frequency)
    return prevalence_words | manual_words, document_frequency


def jaccard_similarity(name_a: str, name_b: str) -> float:
    tokens_a, tokens_b = set(name_a.split()), set(name_b.split())
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union) if union else 0.0


def indel_similarity(string_a: str, string_b: str) -> float:
    """Calculate normalized Indel similarity with dynamic programming."""
    if not string_a and not string_b:
        return 100.0

    previous = [0] * (len(string_b) + 1)
    for char_a in string_a:
        current = [0] * (len(string_b) + 1)
        for column, char_b in enumerate(string_b, start=1):
            if char_a == char_b:
                current[column] = previous[column - 1] + 1
            else:
                current[column] = max(previous[column], current[column - 1])
        previous = current

    lcs_length = previous[len(string_b)]
    return 200 * lcs_length / (len(string_a) + len(string_b))


def token_sort_similarity(name_a: str, name_b: str) -> float:
    sorted_a = " ".join(sorted(name_a.split()))
    sorted_b = " ".join(sorted(name_b.split()))
    return indel_similarity(sorted_a, sorted_b)


def evaluate(actual: list[bool], predicted: list[bool]) -> dict[str, float | int]:
    tp = sum(p and a for p, a in zip(predicted, actual))
    tn = sum(not p and not a for p, a in zip(predicted, actual))
    fp = sum(p and not a for p, a in zip(predicted, actual))
    fn = sum(not p and a for p, a in zip(predicted, actual))
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / len(actual) if actual else 0.0,
    }


def main() -> None:
    pairs = pd.read_csv(DATA_PATH)
    common_words = load_common_words()

    for column in ("shpname", "conname"):
        parsed = pairs[column].apply(clean_name)
        pairs[f"{column}_clean"] = parsed.apply(lambda result: result[0])
        pairs[f"{column}_suffix"] = parsed.apply(lambda result: result[1])
        pairs[f"{column}_suffix_form"] = parsed.apply(lambda result: result[2])

    # Summarize legal suffix patterns found in the input names.
    suffix_counts = Counter(
        suffix
        for column in ("shpname_suffix_form", "conname_suffix_form")
        for suffix in pairs[column].dropna()
    )
    suffix_summary = pd.DataFrame(
        [{"observed_suffix": suffix, "count": count}
         for suffix, count in suffix_counts.most_common()]
    )

    # Estimate word prevalence across unique cleaned firm names.
    firm_names = set(pairs["shpname_clean"]) | set(pairs["conname_clean"])
    restricted_words, document_frequency = build_restricted_words(
        firm_names, common_words, MIN_FIRM_PREVALENCE
    )

    restricted_summary = pd.DataFrame(
        [
            {
                "word": token,
                "unique_firm_count": document_frequency[token],
                "firm_name_prevalence": document_frequency[token] / len(firm_names),
                "in_common_word_list": token in common_words,
                "selection_basis": (
                    "Common word and prevalence cutoff"
                    if token in common_words
                    and document_frequency[token] / len(firm_names)
                    >= MIN_FIRM_PREVALENCE
                    else "Illustrative restricted-word example"
                ),
            }
            for token in sorted(restricted_words)
        ]
    )

    def share(name: str, word_set: set[str]) -> float:
        tokens = name.split()
        return sum(token in word_set for token in tokens) / len(tokens) if tokens else 0.0

    pairs["shpname_restricted_share"] = pairs["shpname_clean"].apply(
        lambda name: share(name, restricted_words)
    )
    pairs["conname_restricted_share"] = pairs["conname_clean"].apply(
        lambda name: share(name, restricted_words)
    )
    pairs["shpname_type"] = pairs["shpname_restricted_share"].ge(
        GENERIC_SHARE_THRESHOLD
    ).map({True: "generic", False: "non-generic"})
    pairs["conname_type"] = pairs["conname_restricted_share"].ge(
        GENERIC_SHARE_THRESHOLD
    ).map({True: "generic", False: "non-generic"})

    def has_distinctive_token(name: str) -> bool:
        return any(token not in restricted_words for token in name.split())

    pairs["jaccard_similarity"] = pairs.apply(
        lambda row: jaccard_similarity(row["shpname_clean"], row["conname_clean"]),
        axis=1,
    )
    pairs["character_similarity"] = pairs.apply(
        lambda row: token_sort_similarity(row["shpname_clean"], row["conname_clean"]),
        axis=1,
    )
    pairs["match_candidate"] = pairs.apply(
        lambda row: (
            has_distinctive_token(row["shpname_clean"])
            and has_distinctive_token(row["conname_clean"])
            and (
                row["jaccard_similarity"] >= JACCARD_THRESHOLD
                or row["character_similarity"] >= CHARACTER_THRESHOLD
            )
        ),
        axis=1,
    )

    actual = pairs["known_same_fictional_entity"].astype(bool).tolist()
    base_result = evaluate(actual, pairs["match_candidate"].tolist())

    # Vary arbitrary cutoffs to show how results depend on their choice.
    prevalence_grid = [0.01, 0.02, 0.04]
    jaccard_grid = [0.60, 0.70, 0.80]
    character_grid = [85, 90, 95]
    sensitivity_rows = []

    for prevalence, jaccard_cutoff, character_cutoff in product(
        prevalence_grid, jaccard_grid, character_grid
    ):
        cutoff_words, _ = build_restricted_words(
            firm_names, common_words, prevalence
        )
        predicted = []

        for row in pairs.itertuples():
            distinctive = (
                any(token not in cutoff_words for token in row.shpname_clean.split())
                and any(token not in cutoff_words for token in row.conname_clean.split())
            )
            predicted.append(
                distinctive
                and (
                    row.jaccard_similarity >= jaccard_cutoff
                    or row.character_similarity >= character_cutoff
                )
            )

        sensitivity_rows.append(
            {
                "min_firm_prevalence": prevalence,
                "jaccard_threshold": jaccard_cutoff,
                "character_threshold": character_cutoff,
                **evaluate(actual, predicted),
            }
        )

    sensitivity = pd.DataFrame(sensitivity_rows)
    errors = pairs[
        pairs["match_candidate"]
        != pairs["known_same_fictional_entity"].astype(bool)
    ]

    print(f"Unique cleaned firm names: {len(firm_names)}")
    print("Observed legal suffixes:")
    print(suffix_summary.to_string(index=False))
    print("\nSelected restricted-word candidates:")
    print(restricted_summary.to_string(index=False))
    print("\nBase-case results:")
    print(pd.crosstab(
        pairs["known_same_fictional_entity"],
        pairs["match_candidate"],
        rownames=["Known same fictional entity"],
        colnames=["Name match candidate"],
        margins=True,
    ))
    print("\nBase-case metrics:", base_result)
    print("\nSensitivity results:")
    print(sensitivity.to_string(index=False))
    print("\nMisclassified pairs:")
    print(errors[
        ["pair_id", "shpname", "conname", "jaccard_similarity",
         "character_similarity", "match_candidate",
         "known_same_fictional_entity"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
