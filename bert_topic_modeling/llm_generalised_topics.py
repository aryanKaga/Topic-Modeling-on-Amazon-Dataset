from bertopic import BERTopic
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re
import os
from datetime import datetime

# =====================================
# CONFIG
# =====================================
MODEL_PATH   = r"E:\myProgramme\nlp\bert_topic_modeling\best_bert_topic_model"
LOCAL_LLM    = "google/flan-t5-small"
OUTPUT_FILE  = "topic_labels.txt"
TOP_N_WORDS  = 10   # smaller model handles fewer keywords better
NUM_RUNS     = 2    # fewer candidates — small model has less variety

# =====================================
# LOAD BERTopic
# =====================================
print("Loading BERTopic model ...")
topic_model = BERTopic.load(MODEL_PATH)

# =====================================
# LOAD LOCAL LLM
# =====================================
print("Loading local LLM ...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM)
model     = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_LLM)
device    = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"  → running on {device.upper()}\n")

# =====================================
# LOAD ALREADY-USED LABELS FROM FILE
# =====================================
def load_existing_labels(filepath):
    """
    Parse all 'Topic N: <label>' lines already written to the output file.
    Returns a set of normalised label strings so we never reuse them.
    """
    used = set()
    if not os.path.exists(filepath):
        return used
    pattern = re.compile(r"^Topic\s+\d+:\s+(.+)$")
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                used.add(_normalise(m.group(1)))
    return used


def _normalise(label):
    """Lowercase + collapse whitespace — used for duplicate comparison."""
    return re.sub(r"\s+", " ", label.lower().strip())

# =====================================
# PROMPT TEMPLATES
# =====================================
PROMPT_MAIN = """Task: Create a concise, descriptive topic label.

Instructions:
- Use 2 to 5 words maximum
- Use title case (e.g. "Urban Transportation Policy")
- Be specific and informative, not generic
- Do NOT use filler words like "topics", "keywords", "about", "related"
- Capture the core theme shared by most keywords

Keywords: {keywords}

Topic Label:"""

PROMPT_VERIFY = """Is this a good, specific label for the given keywords?
Answer with KEEP or REVISE, then give the best label in 2-5 words.

Keywords: {keywords}
Label: {label}

Answer:"""

PROMPT_ALT = """The label "{label}" is already taken by another topic.
Create a DIFFERENT label (2-5 words, title case) for these keywords that is clearly distinct.

Keywords: {keywords}

New Topic Label:"""

# =====================================
# HELPERS
# =====================================
def _decode(outputs):
    """Decode and clean a single model output."""
    raw = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    # Strip leading/trailing punctuation and common noise
    raw = re.sub(r"^[^a-zA-Z]+", "", raw)          # remove leading non-alpha
    raw = re.sub(r"\s+", " ", raw)                  # collapse whitespace
    raw = raw.split("\n")[0].strip()                 # first line only
    return raw


def _generate_once(prompt, temperature=0.7):
    """Run one inference pass and return the decoded label."""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=12,
            temperature=temperature,
            do_sample=(temperature > 0),
            num_beams=1,
            repetition_penalty=1.3,
        )
    return _decode(outputs)


def _score_label(label, words):
    """
    Heuristic quality score (higher = better).
    Rewards: correct word-count range, keyword overlap, title-case
    Penalises: generic words, very short/long labels
    """
    GENERIC = {"topic", "topics", "keyword", "keywords", "about",
               "related", "various", "general", "issue", "issues"}

    tokens = label.lower().split()
    word_count = len(tokens)

    # word-count penalty
    if word_count < 2 or word_count > 6:
        return -1

    score = 0

    # keyword overlap bonus
    word_set = {w.lower() for w in words}
    overlap   = sum(1 for t in tokens if t in word_set)
    score    += overlap * 2

    # title-case bonus
    if label == label.title():
        score += 1

    # generic word penalty
    score -= sum(1 for t in tokens if t in GENERIC) * 3

    return score


def _title_case(label):
    """Convert label to title case, preserving acronyms."""
    return " ".join(
        w if w.isupper() and len(w) > 1 else w.capitalize()
        for w in label.split()
    )


def generate_label(words, used_labels: set):
    """
    Generate NUM_RUNS candidate labels, score each, return the best one.
    If the winner duplicates a previously used label, request an alternative
    (up to MAX_RETRIES times) before falling back to a keyword-based suffix.
    """
    MAX_RETRIES = 3
    keyword_str = ", ".join(words)
    prompt      = PROMPT_MAIN.format(keywords=keyword_str)

    candidates  = []

    # --- candidate pass (varied temperatures for diversity) ---
    temps = [0.5, 0.7, 0.9][:NUM_RUNS]
    for temp in temps:
        label = _generate_once(prompt, temperature=temp)
        if label:
            candidates.append(label)

    # --- greedy / beam-search pass (deterministic, often most coherent) ---
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=512).to(device)
    with torch.no_grad():
        beam_out = model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
            num_beams=2,
            repetition_penalty=1.3,
        )
    beam_label = _decode(beam_out)
    if beam_label:
        candidates.append(beam_label)

    # --- pick best ---
    best_label = max(candidates, key=lambda lbl: _score_label(lbl, words))

    # --- optional self-verification pass ---
    verify_prompt = PROMPT_VERIFY.format(keywords=keyword_str, label=best_label)
    verified_raw  = _generate_once(verify_prompt, temperature=0.3)

    # Parse "REVISE <new label>" response
    if verified_raw.upper().startswith("REVISE"):
        revised = re.sub(r"(?i)^revise[:\s]*", "", verified_raw).strip()
        if 2 <= len(revised.split()) <= 6 and revised:
            best_label = revised

    best_label = _title_case(best_label)

    # --- duplicate-resolution loop ---
    for attempt in range(MAX_RETRIES):
        if _normalise(best_label) not in used_labels:
            break                        # unique — done

        print(f"    ⚠  Duplicate '{best_label}' — generating alternative ({attempt + 1}/{MAX_RETRIES}) ...")
        alt_prompt = PROMPT_ALT.format(label=best_label, keywords=keyword_str)
        alt_label  = _title_case(_generate_once(alt_prompt, temperature=0.8 + attempt * 0.1))

        if alt_label and _normalise(alt_label) not in used_labels:
            best_label = alt_label
            break
    else:
        # Hard fallback: append first unique keyword to disambiguate
        for kw in words:
            candidate = _title_case(f"{best_label} {kw.capitalize()}")
            if _normalise(candidate) not in used_labels:
                best_label = candidate
                break

    return best_label


# =====================================
# PROCESS ALL TOPICS → OUTPUT FILE
# =====================================
topics = {
    tid: topic_model.get_topic(tid)
    for tid in topic_model.get_topics().keys()
    if tid != -1   # -1 = outlier / noise bucket
}

total   = len(topics)
results = {}   # topic_id → (label, top_words)

# Load labels already committed to the file (from previous runs)
used_labels: set = load_existing_labels(OUTPUT_FILE)
print(f"  → {len(used_labels)} existing label(s) loaded from file\n")

print(f"Generating labels for {total} topics ...\n")
print("=" * 55)

for idx, (topic_id, words_scores) in enumerate(sorted(topics.items()), 1):
    top_words = [word for word, _ in words_scores[:TOP_N_WORDS]]

    # Pass the live used_labels set; update it immediately after each label
    # so within-run duplicates are also caught.
    label = generate_label(top_words, used_labels)
    used_labels.add(_normalise(label))       # register for subsequent topics

    results[topic_id] = (label, top_words)

    progress = f"[{idx:>3}/{total}]"
    print(f"{progress}  Topic {topic_id:>3}:  {label}")

print("=" * 55)

# ---- write to file ----
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(OUTPUT_FILE, "a", encoding="utf-8") as f:

    f.write("\n")
    f.write("=" * 55 + "\n")
    f.write(f"  BERTopic Labels — generated {timestamp}\n")
    f.write(f"  Model : {LOCAL_LLM}\n")
    f.write(f"  Topics: {total}\n")
    f.write("=" * 55 + "\n\n")

    for topic_id in sorted(results.keys()):
        label, top_words = results[topic_id]

        f.write(f"Topic {topic_id:>3}: {label}\n")
        f.write(f"  Keywords : {', '.join(top_words)}\n")
        f.write("\n")

    f.write("=" * 55 + "\n")

print(f"\nLabels saved to → {OUTPUT_FILE}")
print("Done.")
