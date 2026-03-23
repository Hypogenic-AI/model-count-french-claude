# How Does the Model Count in French?

Investigating how large language models represent and process the French vigesimal (base-20) counting system, where 70="soixante-dix" (60+10), 80="quatre-vingts" (4×20), and 90="quatre-vingt-dix" (4×20+10).

## Key Findings

- **GPT-4.1 has mastered French counting**: 99.7% accuracy on number-to-text, 100% on text-to-number, with zero errors in the vigesimal range (70-99)
- **The vigesimal system creates a tokenization burden**: French vigesimal numbers require 68% more tokens than regular numbers (7.07 vs 4.21, p=2.75e-12)
- **French embeddings encode magnitude more strongly than English**: XLM-RoBERTa PC1 correlates with numeric value at r=-0.796 (French) vs r=-0.380 (English)
- **Vigesimal numbers cluster tightly due to shared morphology**: The shared prefixes ("soixante-dix-", "quatre-vingt-") create natural groupings in embedding space
- **Both errors across all experiments were orthographic, not conceptual**: The model never fails on the vigesimal arithmetic itself

## Project Structure

```
├── REPORT.md              # Full research report with results
├── planning.md            # Research plan and motivation
├── src/
│   ├── experiment1_number_text.py   # Number ↔ text conversion (GPT-4.1)
│   ├── experiment2_sequence.py      # Sequence completion (GPT-4.1)
│   ├── experiment3_embeddings.py    # Embedding analysis (XLM-RoBERTa)
│   └── analysis.py                  # Statistical analysis & visualizations
├── datasets/
│   ├── french_counting_dataset.json # Annotated dataset (0-999)
│   ├── english_counting_dataset.json
│   └── generate_french_counting.py
├── results/
│   ├── experiment1_results.json
│   ├── experiment2_results.json
│   ├── experiment3_results.json
│   ├── analysis_summary.json
│   └── plots/                       # All visualizations
├── papers/                          # Reference papers (14 PDFs)
├── literature_review.md
└── resources.md
```

## Reproduce

```bash
uv venv && source .venv/bin/activate
uv add openai numpy matplotlib scipy scikit-learn num2words transformers torch accelerate

# Run experiments (requires OPENAI_API_KEY and GPU for Exp3)
python src/experiment1_number_text.py
python src/experiment2_sequence.py
python src/experiment3_embeddings.py
python src/analysis.py
```

## Models Used

| Model | Purpose |
|-------|---------|
| GPT-4.1 (OpenAI API) | Behavioral experiments (number-to-text, sequences) |
| XLM-RoBERTa-base (local) | Embedding geometry analysis |

See [REPORT.md](REPORT.md) for the full research report.
