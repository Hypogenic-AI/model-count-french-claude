# Research Plan: How Does the Model Count in French?

## Motivation & Novelty Assessment

### Why This Research Matters
French has a vigesimal (base-20) counting system for numbers 70-99 that requires implicit arithmetic: "soixante-dix" (60+10=70), "quatre-vingts" (4×20=80), "quatre-vingt-dix" (4×20+10=90). This makes French an ideal natural experiment for testing whether LLMs truly understand compositional number structure or merely memorize surface patterns. Understanding how models represent this irregularity has implications for multilingual AI deployment, mathematical reasoning, and our understanding of how neural networks encode numerical knowledge.

### Gap in Existing Work
Prior work (Johnson 2020) showed French scored lowest in multilingual numeracy probing but used only BERT-era models and didn't deeply analyze *why* the vigesimal range is problematic. Chen 2024 showed French ranks 18/20 in arithmetic but didn't isolate the counting system as a factor. Bhattacharya 2025 showed implicit operators are hard for LLMs but didn't focus on French specifically. **No study has systematically mapped how modern LLMs (GPT-4.1, etc.) represent and process the French vigesimal system across multiple tasks.**

### Our Novel Contribution
We conduct a systematic, multi-task investigation of how modern LLMs handle French counting, specifically:
1. Mapping accuracy on number↔text conversion with fine-grained analysis by number range
2. Testing whether models handle vigesimal boundary transitions in counting sequences
3. Analyzing embedding geometry of French number words in a multilingual transformer to see if the vigesimal structure creates distinct representational patterns
4. Comparing French (vigesimal) vs English (decimal) performance to isolate the effect of counting system irregularity

### Experiment Justification
- **Experiment 1 (Number↔Text)**: Directly tests whether LLMs can map between numeric and word forms for the vigesimal range. This is the most basic capability and reveals where errors concentrate.
- **Experiment 2 (Sequence Completion)**: Tests procedural/generative knowledge — can models count *through* vigesimal boundaries (69→70, 79→80, 89→90)?
- **Experiment 3 (Embedding Analysis)**: Reveals *how* the model internally represents French numbers — do vigesimal numbers cluster differently? Is there a number-line structure?

## Research Question
How do modern LLMs represent and process the French vigesimal counting system (numbers 70-99), and does the irregular structure create systematic performance deficits compared to regular decimal ranges?

## Hypothesis Decomposition
- **H1**: LLMs will show significantly lower accuracy on number↔text conversion for vigesimal numbers (70-99) compared to regular decimal numbers (1-69).
- **H2**: LLMs will make more errors at vigesimal boundary transitions (69→70, 79→80, 89→90) in counting sequences.
- **H3**: In embedding space, French vigesimal numbers will show a disrupted number-line structure compared to English numbers, reflecting the compositional irregularity.
- **H4**: Error patterns will be systematic — e.g., confusing "soixante-dix" range with "soixante" range, or failing to apply the 4×20 multiplication.

## Proposed Methodology

### Approach
Three complementary experiments using real LLM APIs (GPT-4.1 via OpenAI) and a local multilingual model (for embeddings). We test numbers 0-999 with special focus on the vigesimal range.

### Experimental Steps

#### Experiment 1: Number↔Text Conversion
1. **Number→French text**: Give the model a number, ask it to produce the French word form
2. **French text→Number**: Give the model a French number word, ask it to produce the digit
3. Test all numbers 0-199 (covering two full vigesimal cycles) + sampled numbers 200-999
4. Compare accuracy: vigesimal (70-99) vs regular (0-69) ranges
5. Categorize errors by type (wrong decade, wrong unit, invalid form, etc.)

#### Experiment 2: Sequence Completion
1. Give the model a counting sequence ending just before a vigesimal boundary
2. Ask it to continue for 5 more numbers
3. Test boundaries: ...67,68,69,? / ...77,78,79,? / ...87,88,89,?
4. Also test mid-range sequences within vigesimal ranges
5. Score: exact match accuracy per position

#### Experiment 3: Embedding Space Analysis
1. Use a multilingual transformer (XLM-RoBERTa or similar) available locally
2. Extract embeddings for French number words 0-99
3. Extract embeddings for English number words 0-99
4. PCA visualization comparing geometric structure
5. Measure whether vigesimal numbers disrupt the number-line ordering

### Baselines
- English number performance (same model, same tasks)
- Regular French range (0-69) as control for vigesimal range (70-99)
- Random baseline for classification metrics

### Evaluation Metrics
- **Accuracy**: Exact match for number↔text conversion
- **Error rate by range**: Vigesimal vs regular, broken down by decade
- **Sequence accuracy**: Per-position accuracy at boundary crossings
- **Embedding metrics**: Spearman correlation between numeric value and PCA dimension, cluster analysis

### Statistical Analysis Plan
- Chi-squared test for accuracy differences between vigesimal and regular ranges
- Fisher's exact test for small-sample comparisons
- Spearman rank correlation for embedding ordering
- Effect sizes (Cohen's h for proportion differences)
- 95% confidence intervals for all accuracy estimates

## Expected Outcomes
- H1 supported: 10-30% accuracy drop in vigesimal range for number↔text tasks
- H2 supported: Boundary transitions will show 2-3x more errors than mid-range
- H3 supported: PCA of French embeddings will show disruption/non-linearity at 70-99
- H4 supported: Errors will cluster into identifiable categories (decade confusion, arithmetic errors)

## Timeline and Milestones
1. Planning & setup: 15 min
2. Experiment 1 implementation + execution: 45 min
3. Experiment 2 implementation + execution: 30 min
4. Experiment 3 implementation + execution: 30 min
5. Analysis and visualization: 30 min
6. Documentation: 20 min

## Potential Challenges
- API rate limits → use batching and caching
- Tokenization differences across models → document and analyze as a feature
- Small effect sizes → use large enough sample (all 0-199 numbers = 200 test cases)

## Success Criteria
- Clear quantitative evidence of vigesimal range performance deficit (or lack thereof)
- Visualization of embedding space showing French number structure
- Error taxonomy with at least 3 distinct error categories
- Statistical tests with reported p-values and effect sizes
