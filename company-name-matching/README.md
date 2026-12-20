# Synthetic Company Name Matching

This project uses text matching to identify potential related-party relationships between exporters and importers. The company names and labels are fictional, and the 50 example pairs are included to present the general methodology, not to report findings from real data.

## Run

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python name_matching.py
```

The script reads `data/synthetic_company_name_pairs_50.csv` and prints observed legal-suffix patterns, selected restricted-word candidates, candidate-match metrics, and a sensitivity table.

## Method overview

- Normalize accents, punctuation, spacing, and selected legal-form suffixes.
- Load English and Spanish common-word lists from wordfreq.
- Count each token once per unique cleaned firm name. Flag common-list words as potentially generic if they appear in at least a specified share of unique names.
- Supplement the frequency-based list with manually selected generic business terms (e.g., comercializadora and distribuidora).
- Require each name to contain at least one token outside the restricted-word list, then compare the full cleaned names using Jaccard token similarity or token-sorted character-level Indel similarity implemented with dynamic programming.
- Compare candidate matches with the synthetic labels and vary key cutoffs in a sensitivity check.
