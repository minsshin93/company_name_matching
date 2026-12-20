# Company Name Matching Algorithm

This project uses text matching to identify potential related-party relationships between exporters and importers. The company names and labels are fictional, and the 50 example pairs are included to present the general methodology, not to report findings from real data.

## Data

The dataset contains 50 fictional exporter–importer name pairs. The synthetic names were designed with reference to patterns in company-name text in actual dataset and reflect common challenges in name matching:

1. Differences in punctuation, spacing, and legal-form suffixes.
2. Spelling variations and minor typos.
3. Generic business terms that appear in the names of different companies.

Each pair is labeled to indicate whether the two names refer to the same fictional company.

## Method overview

- Normalize accents, punctuation, spacing, and selected legal-form suffixes.
- Load English and Spanish common-word lists from wordfreq.
- Count each token once per unique cleaned firm name. Flag common-list words as potentially generic if they appear in at least a specified share of unique names.
- Supplement the frequency-based list with manually selected generic business terms (e.g., comercializadora and distribuidora).
- Require each name to contain at least one token outside the restricted-word list, then compare the full cleaned names using Jaccard token similarity or token-sorted character-level Indel similarity implemented with dynamic programming.
- Compare candidate matches with the synthetic labels and vary key cutoffs in a sensitivity check.
