# Resources Catalog

## Summary

This document catalogs all resources gathered for the research project "How does the model count in French?" — investigating how LLMs represent and process the French counting system's vigesimal structure.

## Papers

Total papers downloaded: 14

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Probing for Multilingual Numerical Understanding | Johnson et al. | 2020 | papers/johnson2020_multilingual_numeracy.pdf | **Core paper**: FR probing on BERT/XLM/DistilBERT |
| 2 | Multilingual Number Puzzles | Bhattacharya et al. | 2025 | papers/bhattacharya2025_multilingual_puzzles.pdf | Implicit vs explicit operators in numeral systems |
| 3 | Sequential Enumeration in LLMs | Hou et al. | 2025 | papers/hou2025_sequential_enumeration.pdf | Counting abilities of modern LLMs |
| 4 | Impact of Language on Arithmetic | Chen et al. | 2024 | papers/chen2024_language_arithmetic_proficiency.pdf | FR ranks 18/20 in LLM arithmetic |
| 5 | Pensez: Rethinking French LLM | Ha | 2025 | papers/ha2025_pensez_french_llm.pdf | French math reasoning via targeted SFT |
| 6 | Representing Numbers in NLP (Survey) | Thawani et al. | 2021 | papers/thawani2021_representing_numbers_nlp.pdf | Taxonomy of numeracy tasks |
| 7 | Do NLP Models Know Numbers? | Wallace et al. | 2019 | papers/wallace2019_nlp_numeracy_probing.pdf | Foundational numeracy probing |
| 8 | Internal Numeracy in ALBERT | Wennberg & Henter | 2024 | papers/wennberg2024_albert_numeracy.pdf | PCA of number embeddings |
| 9 | Number Cookbook | Yang et al. | 2024 | papers/yang2024_number_cookbook.pdf | Comprehensive numeracy benchmark |
| 10 | NumeroLogic | Schwartz et al. | 2024 | papers/schwartz2024_numerologic.pdf | Number encoding for LLM reasoning |
| 11 | Can Neural Networks Do Arithmetic? | Testolin | 2023 | papers/testolin2023_neural_arithmetic.pdf | Survey of neural arithmetic |
| 12 | Transformer Arithmetic via Decomposition | Muffo et al. | 2023 | papers/muffo2023_transformer_arithmetic.pdf | Number decomposition for arithmetic |
| 13 | NUMCoT | Xu et al. | 2024 | papers/xu2024_numcot.pdf | Numerals and units in CoT |
| 14 | MultiNRC | Fabbri et al. | 2025 | papers/fabbri2025_multinrc.pdf | Multilingual reasoning benchmark incl. French |

See papers/README.md for detailed descriptions.

## Datasets

Total datasets created: 3

| Name | Source | Size | Format | Location | Notes |
|------|--------|------|--------|----------|-------|
| French Counting (0-999) | Generated via num2words | 1000 entries, 573KB | JSON | datasets/french_counting_dataset.json | Annotated with vigesimal flags, compositional structure |
| English Counting (0-999) | Generated via num2words | 1000 entries, 143KB | JSON | datasets/english_counting_dataset.json | Comparison dataset |
| French Numbers Sample (0-100) | Generated via num2words | 101 entries | JSON | datasets/french_numbers_sample.json | Quick reference sample |

See datasets/README.md for detailed descriptions and generation instructions.

## Code Repositories

Total repositories cloned: 1

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| multilingual-number-puzzles | github.com/antara-raaghavi/multilingual-number-puzzles | Bhattacharya 2025 experiments | code/multilingual-number-puzzles/ | Contains mathify.py, query scripts, results |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
- Used paper-finder service (diligent mode) with queries on French counting, multilingual numeracy, and number representation in neural networks
- Searched HuggingFace for French numeracy datasets (none found)
- Searched GitHub for paper implementations

### Selection Criteria
- Prioritized papers directly testing French numerical understanding
- Included foundational numeracy probing papers for methodology
- Included modern LLM counting studies for state-of-the-art context
- Selected survey papers for taxonomic framework

### Challenges Encountered
- No existing French counting dataset on HuggingFace or standard benchmarks
- Johnson 2020's code repository link not preserved in paper
- Zhang 2019 (text normalization) paper behind paywall, not on arXiv

### Gaps and Workarounds
- **No French counting dataset** → Created comprehensive annotated dataset using num2words (0-999, with vigesimal annotations)
- **No Belgian/Swiss French dataset** → Can be generated with num2words `lang='fr_BE'` / `lang='fr_CH'` (recommended for experiments)
- **Limited French-specific probing work** → Johnson 2020 provides baseline; our experiments will extend significantly

## Recommendations for Experiment Design

1. **Primary dataset**: Custom French counting dataset (datasets/french_counting_dataset.json) — 1000 numbers with vigesimal annotations
2. **Baseline methods**:
   - Replicate Johnson 2020's probing approach on modern multilingual models
   - Direct prompting of LLMs for number→text and text→number tasks
   - Compare performance on vigesimal (70-99) vs. regular (1-69) ranges
3. **Evaluation metrics**: Accuracy, error rate by number range, tokenization analysis
4. **Code to adapt**: Bhattacharya 2025's mathify.py for constructing controlled numeral problems; num2words for data generation
