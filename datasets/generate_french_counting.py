"""
generate_french_counting.py
============================
Generates a comprehensive French counting dataset (0-999) using num2words,
with annotations relevant to studying how LLMs process the French vigesimal
(base-20) counting system.

French counting irregularities:
  - 70-79: soixante-dix (60+10) through soixante-dix-neuf (60+19)
  - 80-89: quatre-vingts (4x20) through quatre-vingt-neuf (4x20+9)
  - 90-99: quatre-vingt-dix (4x20+10) through quatre-vingt-dix-neuf (4x20+19)

Output files:
  - datasets/french_counting_dataset.json   (0-999, French + annotations)
  - datasets/english_counting_dataset.json  (0-999, English comparison)
  - datasets/README.md                      (documentation)
"""

import json
import re
from pathlib import Path

try:
    from num2words import num2words
except ImportError:
    raise SystemExit("num2words not installed. Run: uv pip install num2words")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VIGESIMAL_RANGES = {
    "soixante-dix": (70, 79),     # 60+10 ... 60+19
    "quatre-vingts": (80, 89),    # 4*20 ... 4*20+9
    "quatre-vingt-dix": (90, 99), # 4*20+10 ... 4*20+19
}


def get_vigesimal_flag(n: int) -> bool:
    """Return True if the number falls in a vigesimal (base-20) range."""
    base = n % 100
    return 70 <= base <= 99


def get_vigesimal_range_name(n: int) -> str | None:
    """Return the name of the vigesimal range, or None for regular numbers."""
    base = n % 100
    if 70 <= base <= 79:
        return "soixante-dix"
    if 80 <= base <= 89:
        return "quatre-vingts"
    if 90 <= base <= 99:
        return "quatre-vingt-dix"
    return None


def get_compositional_structure(n: int) -> dict:
    """
    Return a description of the compositional arithmetic structure for the
    vigesimal part of the number.

    For numbers outside 70-99 (mod 100), returns a simple decimal description.
    """
    hundreds = n // 100
    remainder = n % 100

    parts = []
    if hundreds > 0:
        parts.append({"value": hundreds * 100, "description": f"{hundreds}*100"})

    if remainder == 0:
        if hundreds > 0:
            return {"components": parts, "arithmetic": f"{hundreds}*100"}
        return {"components": [{"value": 0, "description": "0"}], "arithmetic": "0"}

    if 70 <= remainder <= 79:
        ones = remainder - 60
        parts.append({"value": 60, "description": "60 (soixante)"})
        parts.append({"value": ones, "description": f"{ones} ({num2words(ones, lang='fr')})"})
        arith = f"({hundreds}*100 + " if hundreds else "("
        arith += f"60 + {ones})"
        if not hundreds:
            arith = f"60 + {ones}"
    elif 80 <= remainder <= 89:
        ones = remainder - 80
        parts.append({"value": 80, "description": "4*20 (quatre-vingts)"})
        if ones > 0:
            parts.append({"value": ones, "description": f"{ones} ({num2words(ones, lang='fr')})"})
        arith = f"({hundreds}*100 + " if hundreds else "("
        arith += f"4*20 + {ones})" if ones else f"4*20)"
        if not hundreds:
            arith = f"4*20 + {ones}" if ones else "4*20"
    elif 90 <= remainder <= 99:
        ones = remainder - 90
        parts.append({"value": 80, "description": "4*20 (quatre-vingts)"})
        parts.append({"value": 10, "description": "10 (dix)"})
        if ones > 0:
            parts.append({"value": ones, "description": f"{ones} ({num2words(ones, lang='fr')})"})
        arith = f"({hundreds}*100 + " if hundreds else "("
        arith += f"4*20 + 10 + {ones})" if ones else f"4*20 + 10)"
        if not hundreds:
            arith = f"4*20 + 10 + {ones}" if ones else "4*20 + 10"
    else:
        # Decimal range
        tens = (remainder // 10) * 10
        ones = remainder % 10
        if tens > 0 and ones > 0:
            parts.append({"value": tens, "description": f"{tens}"})
            parts.append({"value": ones, "description": f"{ones}"})
            arith = f"{hundreds}*100 + {tens} + {ones}" if hundreds else f"{tens} + {ones}"
        elif tens > 0:
            parts.append({"value": tens, "description": f"{tens}"})
            arith = f"{hundreds}*100 + {tens}" if hundreds else f"{tens}"
        else:
            parts.append({"value": ones, "description": f"{ones}"})
            arith = f"{hundreds}*100 + {ones}" if hundreds else f"{ones}"

    return {"components": parts, "arithmetic": arith}


def approximate_token_count(text: str) -> int:
    """
    Rough approximation of BPE token count for a French number word.
    French hyphenated compound words are typically split at hyphens by most
    tokenizers. This is a heuristic; actual counts depend on the tokenizer.
    """
    # Split on hyphens and spaces, count resulting segments
    segments = re.split(r"[-\s]+", text.strip())
    # Each segment is approximately 1-2 tokens; accented chars stay as one token
    # in most modern tokenizers (GPT-4, Llama, etc.)
    return len(segments)


def build_entry(n: int) -> dict:
    french_text = num2words(n, lang="fr")
    english_text = num2words(n, lang="en")
    is_vigesimal = get_vigesimal_flag(n)
    vigesimal_range = get_vigesimal_range_name(n)
    structure = get_compositional_structure(n)
    approx_tokens = approximate_token_count(french_text)

    return {
        "number": n,
        "french": french_text,
        "english": english_text,
        "is_vigesimal": is_vigesimal,
        "vigesimal_range": vigesimal_range,
        "compositional_structure": structure,
        "approx_french_token_count": approx_tokens,
        "french_word_count": len(french_text.replace("-", " ").split()),
        "english_word_count": len(english_text.replace("-", " ").split()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out_dir = Path(__file__).parent

    # --- Full dataset 0-999 ---
    print("Generating numbers 0-999...")
    entries = [build_entry(n) for n in range(1000)]

    french_path = out_dir / "french_counting_dataset.json"
    with open(french_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(entries)} entries to {french_path}")

    # --- English comparison dataset ---
    english_entries = [
        {
            "number": e["number"],
            "english": e["english"],
            "french": e["french"],
            "is_vigesimal_in_french": e["is_vigesimal"],
        }
        for e in entries
    ]
    english_path = out_dir / "english_counting_dataset.json"
    with open(english_path, "w", encoding="utf-8") as f:
        json.dump(english_entries, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(english_entries)} entries to {english_path}")

    # --- Summary statistics ---
    vigesimal_count = sum(1 for e in entries if e["is_vigesimal"])
    avg_fr_tokens = sum(e["approx_french_token_count"] for e in entries) / len(entries)
    avg_en_words = sum(e["english_word_count"] for e in entries) / len(entries)
    avg_fr_words = sum(e["french_word_count"] for e in entries) / len(entries)

    vigesimal_entries = [e for e in entries if e["is_vigesimal"]]
    avg_viges_tokens = (
        sum(e["approx_french_token_count"] for e in vigesimal_entries)
        / len(vigesimal_entries)
        if vigesimal_entries else 0
    )
    regular_entries = [e for e in entries if not e["is_vigesimal"]]
    avg_reg_tokens = (
        sum(e["approx_french_token_count"] for e in regular_entries)
        / len(regular_entries)
        if regular_entries else 0
    )

    print("\n--- Summary Statistics ---")
    print(f"Total entries: {len(entries)}")
    print(f"Vigesimal entries (70-79, 80-89, 90-99 mod 100): {vigesimal_count}")
    print(f"Avg approx French token count (all): {avg_fr_tokens:.2f}")
    print(f"Avg approx French token count (vigesimal): {avg_viges_tokens:.2f}")
    print(f"Avg approx French token count (regular):   {avg_reg_tokens:.2f}")
    print(f"Avg French word count: {avg_fr_words:.2f}")
    print(f"Avg English word count: {avg_en_words:.2f}")

    # --- Write README ---
    readme_path = out_dir / "README.md"
    readme = f"""# Datasets: How Does the Model Count in French?

## Overview

This directory contains datasets for studying how large language models
represent and process the French counting system, with emphasis on the
**vigesimal (base-20) irregularities** that make French numerals structurally
different from English and most other Indo-European languages.

## French Counting Irregularities

Standard decimal counting breaks down at 70 in French:

| Number | French        | Literal meaning     | Structure |
|--------|---------------|---------------------|-----------|
| 70     | soixante-dix  | sixty-ten           | 60 + 10   |
| 75     | soixante-quinze | sixty-fifteen     | 60 + 15   |
| 79     | soixante-dix-neuf | sixty-nineteen  | 60 + 19   |
| 80     | quatre-vingts | four-twenties       | 4 × 20    |
| 81     | quatre-vingt-un | four-twenty-one   | 4×20 + 1  |
| 90     | quatre-vingt-dix | four-twenty-ten | 4×20 + 10 |
| 95     | quatre-vingt-quinze | four-twenty-fifteen | 4×20+15 |
| 99     | quatre-vingt-dix-neuf | four-twenty-nineteen | 4×20+19 |

These irregularities require a model to perform implicit arithmetic
(addition and multiplication) to map number words to quantities — unlike
English where numerals follow a strict additive decimal pattern.

## Files

| File | Description |
|------|-------------|
| `french_numbers_sample.json` | Numbers 0-100 with French and English text (quick reference) |
| `french_counting_dataset.json` | Full dataset 0-999, French + annotations |
| `english_counting_dataset.json` | English comparison dataset 0-999 |
| `generate_french_counting.py` | Script to regenerate datasets |

## Dataset Schema (`french_counting_dataset.json`)

Each entry is a JSON object:

```json
{{
  "number": 75,
  "french": "soixante-quinze",
  "english": "seventy-five",
  "is_vigesimal": true,
  "vigesimal_range": "soixante-dix",
  "compositional_structure": {{
    "components": [
      {{"value": 60, "description": "60 (soixante)"}},
      {{"value": 15, "description": "15 (quinze)"}}
    ],
    "arithmetic": "60 + 15"
  }},
  "approx_french_token_count": 2,
  "french_word_count": 2,
  "english_word_count": 2
}}
```

### Fields

- **number**: Integer value (0-999)
- **french**: French number word generated by `num2words` (lang='fr')
- **english**: English number word generated by `num2words` (lang='en')
- **is_vigesimal**: `true` if the number's last two digits are in 70-99 range
- **vigesimal_range**: One of `"soixante-dix"` (70-79), `"quatre-vingts"` (80-89),
  `"quatre-vingt-dix"` (90-99), or `null`
- **compositional_structure**: Breakdown of the arithmetic structure
- **approx_french_token_count**: Heuristic token count (segments split by hyphens/spaces)
- **french_word_count**: Word count after replacing hyphens with spaces
- **english_word_count**: Word count for English equivalent

## Statistics

- Total entries: {len(entries)}
- Vigesimal entries: {vigesimal_count} ({vigesimal_count/len(entries)*100:.1f}%)
- Avg French token count (all): {avg_fr_tokens:.2f}
- Avg French token count (vigesimal): {avg_viges_tokens:.2f}
- Avg French token count (regular): {avg_reg_tokens:.2f}

## Source

Number words generated using the [num2words](https://github.com/savoirfairelinux/num2words)
Python package (v0.5.x), which implements the standard French counting system
as used in France (not Belgian/Swiss variants where 70=septante, 80=huitante/octante).

## Related External Datasets

| Dataset | URL | Relevance |
|---------|-----|-----------|
| facebook/linguini | https://huggingface.co/datasets/facebook/linguini | Language-agnostic linguistic reasoning benchmark |
| ambean/lingOly | https://huggingface.co/datasets/ambean/lingOly | Linguistics olympiad problems including number systems |
| multilingual-number-puzzles | https://github.com/antara-raaghavi/multilingual-number-puzzles | Bhattacharya 2025 multilingual number puzzle experiments |

## Generation

To regenerate:

```bash
source .venv/bin/activate
python datasets/generate_french_counting.py
```
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"\nSaved README to {readme_path}")


if __name__ == "__main__":
    main()
