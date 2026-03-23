# Literature Review: How Does the Model Count in French?

## Research Area Overview

This review examines how large language models (LLMs) represent and process the French counting system, which features a counterintuitive vigesimal (base-20) structure for numbers 70-99. While most European languages use a straightforward decimal system, French employs forms like *soixante-dix* (60+10=70), *quatre-vingts* (4×20=80), and *quatre-vingt-dix* (4×20+10=90). This irregularity makes French an ideal test case for studying whether LLMs truly understand compositional number structure or merely memorize surface patterns.

The relevant literature spans three intersecting areas: (1) multilingual numerical understanding in LLMs, (2) general numeracy and counting in neural models, and (3) internal number representations in transformers.

---

## Key Papers

### Paper 1: Probing for Multilingual Numerical Understanding in Transformer-Based Language Models
- **Authors**: Johnson, Mak, Barker, Loessberg-Zahl (2020)
- **Source**: arXiv:2010.06666
- **Key Contribution**: First multilingual probing study of numerical understanding in transformers, explicitly including French.
- **Methodology**: Two probing tasks on DistilBERT, XLM, and BERT across English, Japanese, Danish, and French: (1) grammaticality judgment of number words, (2) value comparison of number pairs. Used `num2words` to generate number words 0-999. MLP classifier on frozen pretrained embeddings.
- **Datasets Used**: Custom-generated, 30K train / 10K val / 10K test per task per language.
- **Results**:
  - Task 1 (grammaticality): French consistently scored **lowest** among all languages (0.56-0.91 depending on model/variant). Japanese and English performed best.
  - Task 2 (value comparison): Near-chance performance across all languages (0.50-0.70), with French around 0.50-0.70.
  - Bare numbers always outperformed numbers in sentences.
  - DistilBERT > XLM > BERT across both tasks.
- **Code Available**: GitHub repo mentioned but link not preserved in paper.
- **Relevance**: **Directly relevant** — demonstrates that French's vigesimal system correlates with lower grammaticality judgment accuracy, and that all models struggle with French number magnitude understanding.

### Paper 2: Investigating the Interaction of Linguistic and Mathematical Reasoning in LLMs Using Multilingual Number Puzzles
- **Authors**: Bhattacharya, Papadimitriou, Davidson, Alvarez-Melis (2025)
- **Source**: arXiv:2506.13886 (EMNLP 2025)
- **Key Contribution**: Demonstrates that LLMs cannot infer implicit compositional structure of numeral systems — directly relevant to French's implicit operations (e.g., *vingt-neuf* = 20+9).
- **Methodology**: Used Linguistics Olympiad-style problems with 10 languages. Standardized problems with dummy tokens to control for memorization. Varied operator explicitness: implicit (A B), explicit familiar (+), explicit unfamiliar (α), explicit word (xebrut).
- **Results**:
  - Models only solve problems reliably when operators are **explicit and familiar** (e.g., "A + B").
  - Implicit operators (as in natural language): o1-mini ~10% accuracy; with explicit familiar symbols: ~80%.
  - Providing language name as context helps in implicit condition (+30% boost).
  - Individual features (base, order) don't hinder models; the barrier is **implicit compositional structure**.
- **Code Available**: https://github.com/antara-raaghavi/multilingual-number-puzzles
- **Relevance**: **Highly relevant** — French counting requires inferring implicit operations (soixante-dix = 60+10), exactly the kind of implicit structure LLMs fail to process.

### Paper 3: Sequential Enumeration in Large Language Models
- **Authors**: Hou, Zorzi, Testolin (2025)
- **Source**: arXiv:2512.04727
- **Key Contribution**: Systematic study of counting abilities in LLMs (GPT-5, GPT-4.1, Gemini 2.5, Llama 70B, Qwen 32B).
- **Methodology**: Naming (how-many) and production (give-N) tasks with letters and words. Four prompting conditions: explicit counting, spontaneous, mental, forbid counting. Also analyzed neural dynamics via PCA of Llama embeddings.
- **Results**:
  - No model spontaneously engages in counting without explicit prompting.
  - Explicit counting prompting achieves high accuracy in production but lower in naming.
  - Tokenization matters: word-level counting > letter-level counting.
  - PCA reveals decade-boundary effects and horseshoe trajectories in mental counting representations.
  - Counting accuracy scales gradually with model size (not emergent phase transition).
- **Code Available**: Not mentioned.
- **Relevance**: Establishes that LLMs struggle with fundamental counting even in English; French's irregular structure would compound these difficulties.

### Paper 4: The Impact of Language on Arithmetic Proficiency
- **Authors**: Chen, Takamura, Kobayashi, Miyao (2024)
- **Source**: NAACL 2024
- **Key Contribution**: Demonstrates that LLM arithmetic performance is **not language-neutral**, with up to 11% gap across 20 languages.
- **Methodology**: 39,708 arithmetic expressions (addition/subtraction, 1-16 digits) tested across 20 languages on GPT-3.5.
- **Results**:
  - **French ranks 18th out of 20 languages** (56.90% overall accuracy).
  - English ranks 1st (62.44%).
  - Performance degrades sharply with digit count.
  - Self-verification doesn't help.
- **Relevance**: **Directly relevant** — quantifies the French-specific deficit in LLM arithmetic performance.

### Paper 5: Pensez: Less Data, Better Reasoning — Rethinking French LLM
- **Authors**: Ha (2025)
- **Source**: arXiv:2503.13661
- **Key Contribution**: Shows that targeted bilingual (English-French) fine-tuning on only 2,000 samples can significantly improve French mathematical reasoning.
- **Methodology**: SFT of Qwen2.5-7B on curated Pensez-2k dataset (1:1 English-French). Three-stage data filtering.
- **Results**: +20% on AIME25, +12% on French MATH level 5. Demonstrates English-centric training creates systematic French performance gap.
- **Relevance**: Shows French math reasoning can be improved with targeted training, but the baseline gap confirms models struggle with French numerical tasks.

### Paper 6: Do NLP Models Know Numbers? Probing Numeracy in Embeddings
- **Authors**: Wallace, Wang, Li, Singh, Gardner (2019)
- **Source**: EMNLP 2019, arXiv:1909.07940
- **Key Contribution**: Foundational probing study showing numeracy is latently present in embeddings.
- **Results**: GloVe/Word2Vec encode magnitude up to ~1,000. Character-level (ELMo) best; BERT (subword) weakest. Word-form numbers degrade QA performance.
- **Relevance**: Subword tokenization issues are amplified for French, where number words are longer and compositionally irregular.

### Paper 7: Exploring Internal Numeracy in Language Models (ALBERT)
- **Authors**: Wennberg, Henter (2024)
- **Source**: arXiv:2404.16574
- **Key Contribution**: PCA analysis of ALBERT embeddings reveals learned number line structure.
- **Results**: Models learn near-linear ordering of numbers purely from text. Digit and word-form numbers cluster separately but align directionally. Powers of 2 and multiples of 10 have anomalous positions.
- **Relevance**: Raises question of whether French number words (with vigesimal structure) would show different geometric properties in embedding space.

### Paper 8: Representing Numbers in NLP: A Survey and a Vision
- **Authors**: Thawani, Pujara, Szekely, Ilievski (2021)
- **Source**: arXiv:2103.13136
- **Key Contribution**: Comprehensive taxonomy of numeracy tasks and number representation methods.
- **Relevance**: Provides framework for categorizing our experimental approach (exact vs. approximate, abstract vs. grounded numeracy).

---

## Common Methodologies

1. **Probing classifiers** on frozen embeddings (Johnson 2020, Wallace 2019, Wennberg 2024) — train small MLPs to test what information is encoded.
2. **Direct evaluation** of LLM outputs on arithmetic/counting tasks (Chen 2024, Hou 2025, Bhattacharya 2025).
3. **Embedding geometry analysis** via PCA/dimensionality reduction (Wennberg 2024, Hou 2025).
4. **Controlled ablation** of problem features like operator explicitness, number base, language (Bhattacharya 2025).
5. **Synthetic data generation** using `num2words` for multilingual number word datasets (Johnson 2020).

## Standard Baselines

- Multilingual BERT (base-multilingual-cased) — commonly used baseline for multilingual probing
- XLM (xlm-mlm-100-1280) — cross-lingual model
- GPT-3.5/GPT-4 for generative evaluation
- Random/chance baselines (50% for binary classification)

## Evaluation Metrics

- **Accuracy** for classification tasks (grammaticality, value comparison)
- **Mean Absolute Error (MAE)** for counting tasks
- **Per-language ranking** for multilingual comparisons
- **Normalized Absolute Error** for scale-invariant counting evaluation

## Datasets in the Literature

| Dataset | Used By | Task | Languages |
|---------|---------|------|-----------|
| Custom num2words generated | Johnson 2020 | Grammaticality + value comparison | EN, FR, DA, JA |
| Synthetic arithmetic expressions | Chen 2024 | Addition/subtraction | 20 languages incl. FR |
| Pensez-2k | Ha 2025 | Math reasoning SFT | EN, FR |
| DROP | Wallace 2019 | Reading comprehension with numeracy | EN |
| LingOly + Linguini | Bhattacharya 2025 | Number system puzzles | Multilingual |

## Gaps and Opportunities

1. **No systematic study of French counting specifically** — Johnson 2020 includes French but as one of four languages, not the focus. No paper deeply analyzes the vigesimal system's impact on model representations.
2. **Modern LLMs untested on French counting** — Most probing work uses BERT-era models. How do Claude, GPT-4, Llama 3 handle French counting?
3. **No embedding-level analysis of French number words** — Wennberg 2024's approach on ALBERT could be applied to multilingual models with French.
4. **Tokenization effects unexplored for French** — French number words are longer and more compositional; tokenizer behavior on "quatre-vingt-dix" vs. "ninety" is unstudied.
5. **Generation tasks in French** — Can models correctly generate number sequences in French? Do they produce valid vigesimal forms?

## Recommendations for Our Experiment

Based on literature review:

- **Recommended datasets**:
  - Custom-generated French counting dataset (0-999+) using `num2words` — already created
  - Comparison with English, Belgian French (which uses "septante", "nonante"), and Swiss French
  - Synthetic arithmetic expressions following Chen 2024's methodology

- **Recommended baselines**:
  - Multilingual BERT (for probing comparison with Johnson 2020)
  - Modern LLMs: Claude, GPT-4, Llama 3 (for generative evaluation)
  - Compare standard French vs. Belgian/Swiss French number forms

- **Recommended metrics**:
  - Accuracy on grammaticality judgment
  - Accuracy on number-to-text and text-to-number conversion
  - Error analysis by number range (especially 70-99 vigesimal range vs. 1-69 regular range)
  - Tokenization analysis (token count, subword boundaries)

- **Methodological considerations**:
  - Use `num2words` with `lang='fr'` for standard French and `lang='fr_BE'` for Belgian French
  - Include both bare numbers and numbers in sentence context
  - Test both directions: number→text and text→number
  - Analyze errors specifically in the 70-99 range where vigesimal forms appear
  - Compare implicit vs. explicit compositional structure (following Bhattacharya 2025)
