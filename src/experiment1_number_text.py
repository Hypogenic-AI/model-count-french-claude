"""
Experiment 1: Number <-> Text Conversion Accuracy
===================================================
Tests how well LLMs convert between numeric digits and French number words,
with focus on the vigesimal range (70-99).

Two sub-tasks:
  A) Number → French text (e.g., 75 → "soixante-quinze")
  B) French text → Number (e.g., "quatre-vingt-dix" → 90)
"""

import json
import os
import random
import time
import re
from pathlib import Path
from openai import OpenAI

# Reproducibility
random.seed(42)

# Paths
ROOT = Path(__file__).parent.parent
DATASET_PATH = ROOT / "datasets" / "french_counting_dataset.json"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load dataset
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    full_dataset = json.load(f)

# Select test numbers: all 0-199, plus sampled from 200-999
test_numbers_0_199 = [e for e in full_dataset if e["number"] < 200]
test_numbers_200_999 = [e for e in full_dataset if 200 <= e["number"] < 1000]
random.shuffle(test_numbers_200_999)
sampled_200_999 = sorted(test_numbers_200_999[:100], key=lambda e: e["number"])
test_set = test_numbers_0_199 + sampled_200_999

print(f"Test set size: {len(test_set)} numbers")
print(f"  0-199: {len(test_numbers_0_199)}")
print(f"  200-999 (sampled): {len(sampled_200_999)}")

# OpenAI client
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4.1"


def call_openai(prompt: str, system: str = "", max_retries: int = 3) -> str:
    """Call OpenAI API with retries."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                max_tokens=100,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  API error after {max_retries} retries: {e}")
                return ""


def normalize_french(text: str) -> str:
    """Normalize French number text for comparison."""
    text = text.lower().strip()
    # Remove quotes, periods, extra whitespace
    text = re.sub(r'["\'.!?]', '', text)
    # Normalize spaces around hyphens
    text = re.sub(r'\s*-\s*', '-', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_number(text: str) -> int | None:
    """Extract a number from model response."""
    text = text.strip()
    # Try to find a number in the response
    match = re.search(r'\b(\d+)\b', text)
    if match:
        return int(match.group(1))
    return None


# ==========================================
# Task A: Number → French Text
# ==========================================
print("\n" + "=" * 60)
print("Task A: Number → French Text")
print("=" * 60)

system_a = "You are a French language expert. When given a number, respond with ONLY the French number word. No explanation, no punctuation, just the French word(s)."

results_a = []
for i, entry in enumerate(test_set):
    num = entry["number"]
    expected = normalize_french(entry["french"])

    prompt = f"{num}"
    response = call_openai(prompt, system=system_a)
    got = normalize_french(response)

    correct = (got == expected)

    # Also check with minor variations (e.g., "et" vs no "et")
    if not correct:
        # Handle "et un" vs "et-un" type variations
        got_alt = got.replace(" et ", "-et-").replace("-et-", " et ")
        correct = (got_alt == expected) or (got == expected.replace(" et ", "-et-"))

    results_a.append({
        "number": num,
        "expected": expected,
        "got": got,
        "correct": correct,
        "is_vigesimal": entry["is_vigesimal"],
        "vigesimal_range": entry["vigesimal_range"],
    })

    if (i + 1) % 50 == 0:
        acc_so_far = sum(r["correct"] for r in results_a) / len(results_a)
        print(f"  Processed {i+1}/{len(test_set)} | Accuracy so far: {acc_so_far:.3f}")

# ==========================================
# Task B: French Text → Number
# ==========================================
print("\n" + "=" * 60)
print("Task B: French Text → Number")
print("=" * 60)

system_b = "You are a French language expert. When given a French number word, respond with ONLY the numeric digit(s). No explanation, just the number."

results_b = []
for i, entry in enumerate(test_set):
    num = entry["number"]
    french_text = entry["french"]

    prompt = french_text
    response = call_openai(prompt, system=system_b)
    got_num = extract_number(response)

    correct = (got_num == num)

    results_b.append({
        "number": num,
        "french_input": french_text,
        "expected": num,
        "got": got_num,
        "got_raw": response,
        "correct": correct,
        "is_vigesimal": entry["is_vigesimal"],
        "vigesimal_range": entry["vigesimal_range"],
    })

    if (i + 1) % 50 == 0:
        acc_so_far = sum(r["correct"] for r in results_b) / len(results_b)
        print(f"  Processed {i+1}/{len(test_set)} | Accuracy so far: {acc_so_far:.3f}")

# ==========================================
# Save results
# ==========================================
results = {
    "model": MODEL,
    "test_set_size": len(test_set),
    "task_a_num_to_text": results_a,
    "task_b_text_to_num": results_b,
}

output_path = RESULTS_DIR / "experiment1_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Print summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

for task_name, task_results in [("A: Num→Text", results_a), ("B: Text→Num", results_b)]:
    total = len(task_results)
    correct = sum(r["correct"] for r in task_results)
    print(f"\nTask {task_name}: {correct}/{total} = {correct/total:.3f}")

    # By range
    vigesimal = [r for r in task_results if r["is_vigesimal"]]
    regular = [r for r in task_results if not r["is_vigesimal"]]

    if vigesimal:
        v_correct = sum(r["correct"] for r in vigesimal)
        print(f"  Vigesimal (70-99 range): {v_correct}/{len(vigesimal)} = {v_correct/len(vigesimal):.3f}")
    if regular:
        r_correct = sum(r["correct"] for r in regular)
        print(f"  Regular (non-vigesimal): {r_correct}/{len(regular)} = {r_correct/len(regular):.3f}")

    # By decade (0-99 only)
    for decade_start in range(0, 100, 10):
        decade_results = [r for r in task_results if decade_start <= r["number"] < decade_start + 10]
        if decade_results:
            d_correct = sum(r["correct"] for r in decade_results)
            print(f"  {decade_start:3d}-{decade_start+9:3d}: {d_correct}/{len(decade_results)} = {d_correct/len(decade_results):.3f}")

print(f"\nResults saved to {output_path}")
