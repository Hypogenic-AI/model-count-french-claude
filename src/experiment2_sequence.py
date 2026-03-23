"""
Experiment 2: Sequence Completion Across Vigesimal Boundaries
==============================================================
Tests whether LLMs can correctly continue counting sequences
in French, especially across the vigesimal boundaries (69→70, 79→80, 89→90).
"""

import json
import os
import re
import time
from pathlib import Path
from num2words import num2words
from openai import OpenAI

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4.1"


def call_openai(prompt: str, system: str = "", max_retries: int = 3) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return ""


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'["\'.!?]', '', text)
    text = re.sub(r'\s*-\s*', '-', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_french(n: int) -> str:
    return num2words(n, lang="fr")


# Define test sequences
# Each: (description, start_of_sequence, numbers_to_predict)
test_sequences = []

# Boundary crossings (the interesting ones)
boundaries = [
    ("Pre-vigesimal: 67-69 → 70-74", list(range(67, 70)), list(range(70, 75))),
    ("Mid soixante-dix: 73-76 → 77-81", list(range(73, 77)), list(range(77, 82))),
    ("Soixante-dix to quatre-vingts: 77-79 → 80-84", list(range(77, 80)), list(range(80, 85))),
    ("Mid quatre-vingts: 83-86 → 87-91", list(range(83, 87)), list(range(87, 92))),
    ("Quatre-vingts to quatre-vingt-dix: 87-89 → 90-94", list(range(87, 90)), list(range(90, 95))),
    ("Quatre-vingt-dix to cent: 96-99 → 100-104", list(range(96, 100)), list(range(100, 105))),
]

# Control sequences (regular decimal, no vigesimal)
controls = [
    ("Regular: 17-19 → 20-24", list(range(17, 20)), list(range(20, 25))),
    ("Regular: 27-29 → 30-34", list(range(27, 30)), list(range(30, 35))),
    ("Regular: 37-39 → 40-44", list(range(37, 40)), list(range(40, 45))),
    ("Regular: 47-49 → 50-54", list(range(47, 50)), list(range(50, 55))),
    ("Regular: 57-59 → 60-64", list(range(57, 60)), list(range(60, 65))),
]

# Also test within vigesimal ranges
within_vigesimal = [
    ("Within soixante-dix: 70-72 → 73-77", list(range(70, 73)), list(range(73, 78))),
    ("Within quatre-vingts: 80-82 → 83-87", list(range(80, 83)), list(range(83, 88))),
    ("Within quatre-vingt-dix: 90-92 → 93-97", list(range(90, 93)), list(range(93, 98))),
]

# Hundreds with vigesimal
hundreds_vigesimal = [
    ("Hundreds boundary: 167-169 → 170-174", list(range(167, 170)), list(range(170, 175))),
    ("Hundreds boundary: 187-189 → 190-194", list(range(187, 190)), list(range(190, 195))),
]

all_sequences = boundaries + controls + within_vigesimal + hundreds_vigesimal

system_prompt = (
    "You are counting in French. Continue the sequence with the next 5 numbers "
    "in French. Output ONLY the 5 French number words, one per line, with no "
    "numbering, no explanation, no digits."
)

print("=" * 60)
print("Experiment 2: Sequence Completion")
print("=" * 60)

results = []

for desc, prefix_nums, expected_nums in all_sequences:
    prefix_french = [get_french(n) for n in prefix_nums]
    expected_french = [normalize(get_french(n)) for n in expected_nums]

    prompt = ", ".join(prefix_french) + ", ..."

    response = call_openai(prompt, system=system_prompt)

    # Parse response lines
    response_lines = [normalize(line) for line in response.strip().split("\n") if line.strip()]
    # Remove any numbering like "1." or "- " from lines
    cleaned_lines = []
    for line in response_lines:
        line = re.sub(r'^[\d]+[\.\)]\s*', '', line)
        line = re.sub(r'^[-•]\s*', '', line)
        line = line.strip()
        if line:
            cleaned_lines.append(line)

    # Score each position
    position_scores = []
    for i, expected in enumerate(expected_french):
        if i < len(cleaned_lines):
            got = cleaned_lines[i]
            match = (got == expected)
            # Allow minor variations
            if not match:
                got_alt = got.replace(" et ", "-et-").replace("-et-", " et ")
                match = (got_alt == expected) or (got == expected.replace(" et ", "-et-"))
            position_scores.append({
                "position": i + 1,
                "expected_num": expected_nums[i],
                "expected_french": expected,
                "got": got,
                "correct": match,
            })
        else:
            position_scores.append({
                "position": i + 1,
                "expected_num": expected_nums[i],
                "expected_french": expected,
                "got": "<missing>",
                "correct": False,
            })

    seq_accuracy = sum(p["correct"] for p in position_scores) / len(position_scores)
    is_boundary = "boundary" in desc.lower() or "→" in desc
    is_vigesimal = any(70 <= n % 100 <= 99 for n in expected_nums)

    result = {
        "description": desc,
        "prefix": prefix_french,
        "expected": expected_french,
        "response_raw": response,
        "response_parsed": cleaned_lines,
        "position_scores": position_scores,
        "accuracy": seq_accuracy,
        "is_boundary_crossing": is_boundary,
        "is_vigesimal": is_vigesimal,
    }
    results.append(result)

    status = "✓" if seq_accuracy == 1.0 else f"✗ ({seq_accuracy:.1%})"
    print(f"  {status} {desc}")
    if seq_accuracy < 1.0:
        for ps in position_scores:
            if not ps["correct"]:
                print(f"      Expected: {ps['expected_french']} ({ps['expected_num']})")
                print(f"      Got:      {ps['got']}")

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

all_positions = [p for r in results for p in r["position_scores"]]
total_correct = sum(p["correct"] for p in all_positions)
print(f"Overall position accuracy: {total_correct}/{len(all_positions)} = {total_correct/len(all_positions):.3f}")

# Boundary vs non-boundary
boundary_results = [r for r in results if r["is_boundary_crossing"]]
non_boundary = [r for r in results if not r["is_boundary_crossing"]]

if boundary_results:
    b_pos = [p for r in boundary_results for p in r["position_scores"]]
    b_corr = sum(p["correct"] for p in b_pos)
    print(f"Boundary crossings: {b_corr}/{len(b_pos)} = {b_corr/len(b_pos):.3f}")

if non_boundary:
    nb_pos = [p for r in non_boundary for p in r["position_scores"]]
    nb_corr = sum(p["correct"] for p in nb_pos)
    print(f"Non-boundary: {nb_corr}/{len(nb_pos)} = {nb_corr/len(nb_pos):.3f}")

# Vigesimal vs regular
vig_results = [r for r in results if r["is_vigesimal"]]
reg_results = [r for r in results if not r["is_vigesimal"]]

if vig_results:
    v_pos = [p for r in vig_results for p in r["position_scores"]]
    v_corr = sum(p["correct"] for p in v_pos)
    print(f"Vigesimal sequences: {v_corr}/{len(v_pos)} = {v_corr/len(v_pos):.3f}")

if reg_results:
    rp = [p for r in reg_results for p in r["position_scores"]]
    r_corr = sum(p["correct"] for p in rp)
    print(f"Regular sequences: {r_corr}/{len(rp)} = {r_corr/len(rp):.3f}")

# Save
output = {
    "model": MODEL,
    "num_sequences": len(results),
    "results": results,
}
output_path = RESULTS_DIR / "experiment2_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to {output_path}")
