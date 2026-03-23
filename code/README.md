# Cloned Repositories

## Repo 1: multilingual-number-puzzles
- **URL**: https://github.com/antara-raaghavi/multilingual-number-puzzles
- **Paper**: Bhattacharya et al. (2025) "Investigating the interaction of linguistic and mathematical reasoning in language models using multilingual number puzzles" (EMNLP 2025)
- **Purpose**: Contains code for constructing controlled numeral system puzzles and querying LLMs (o1-mini, DeepSeek-R1)
- **Location**: code/multilingual-number-puzzles/
- **Key files**:
  - `code/mathify.py` — Core script for converting linguistic number problems to mathematical format with explicit/implicit operators
  - `code/mathify_new.py` — Updated version of mathify
  - `code/query_o1.py` — Script for querying OpenAI o1-mini
  - `result_files/` — Complete experimental results from the paper
- **How it relates to our research**:
  - The `mathify.py` approach of making operators explicit vs. implicit can be adapted for French counting experiments
  - Their finding that LLMs fail with implicit operators directly explains why French vigesimal forms (which use implicit multiplication and addition) would be challenging
  - Result files provide baselines for comparison
- **Dependencies**: Python, OpenAI API (for o1-mini queries)
