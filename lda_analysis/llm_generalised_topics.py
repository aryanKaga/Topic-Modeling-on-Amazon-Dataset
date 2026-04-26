import pickle
import gensim
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re
import os
from datetime import datetime

# =========================
# CONFIG
# =========================
MODEL_PATH  = "best_lda_model.model"       # path to your saved LDA model
OUTPUT_FILE = "topic_labels.txt"
MAX_RETRIES = 3
LOCAL_LLM   = "google/flan-t5-small"
TOP_N_WORDS = 10
NUM_BEAMS   = 2

print(f"Using model: {LOCAL_LLM}\n")

# =========================
# LOAD LOCAL LLM
# =========================
print("Loading local LLM ...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_LLM)
device    = "cuda" if torch.cuda.is_available() else "cpu"
llm_model.to(device)
print(f"  → running on {device.upper()}\n")

# =========================
# LOAD LDA MODEL
# (supports gensim .model or pickle .pkl — edit if needed)
# =========================
print("Loading LDA model ...")

def load_lda_model(path):
    """
    Try loading as a gensim LdaModel first.
    Falls back to pickle if that fails.
    """
    # gensim saved with model.save("name") → loads from "name" directly
    if os.path.exists(path) or os.path.exists(path + ".expElogbeta.npy"):
        try:
            model = gensim.models.LdaModel.load(path)
            print(f"  ✔ Loaded as gensim LdaModel from: {path}")
            return model, "gensim"
        except Exception:
            pass

    # pickle saved with pickle.dump(model, f)
    pkl_path = path if path.endswith(".pkl") else path + ".pkl"
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            model = pickle.load(f)
        print(f"  ✔ Loaded as pickle from: {pkl_path}")
        return model, "pickle"

    raise FileNotFoundError(
        f"Could not find LDA model at '{path}' or '{path}.pkl'.\n"
        f"Update MODEL_PATH in CONFIG to point to your saved model file."
    )

lda_model, model_type = load_lda_model(MODEL_PATH)

# =========================
# EXTRACT TOP WORDS PER TOPIC
# =========================
print("Extracting topics ...")

def extract_topics(model, model_type, top_n):
    """
    Returns dict: {topic_id (int): [word, word, ...]}
    Works for gensim LdaModel and sklearn LatentDirichletAllocation.
    """
    topics = {}

    if model_type in ("gensim", "pickle") and hasattr(model, "show_topics"):
        # gensim LdaModel
        raw = model.show_topics(num_topics=-1, num_words=top_n, formatted=False)
        for topic_id, word_prob_pairs in raw:
            topics[topic_id] = [word for word, _ in word_prob_pairs]

    elif hasattr(model, "components_"):
        # sklearn LDA — needs the vocabulary from the vectorizer
        # Load your vectorizer separately and pass feature_names here
        raise RuntimeError(
            "sklearn LDA detected. Please also load your CountVectorizer/TfidfVectorizer "
            "and replace this block:\n"
            "  feature_names = vectorizer.get_feature_names_out()\n"
            "  for idx, topic in enumerate(model.components_):\n"
            "      top_idx = topic.argsort()[-top_n:][::-1]\n"
            "      topics[idx] = [feature_names[i] for i in top_idx]"
        )
    else:
        raise ValueError("Unrecognised LDA model type. Check load_lda_model().")

    return topics

all_topics = extract_topics(lda_model, model_type, TOP_N_WORDS)
total = len(all_topics)
print(f"  → {total} topics found\n")

# =========================
# LOAD ALREADY-USED LABELS (cross-run deduplication)
# =========================
def load_existing_labels(filepath):
    used = set()
    if not os.path.exists(filepath):
        return used
    pattern = re.compile(r"^Topic\s+\d+:\s+(.+)$")
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                used.add(m.group(1).strip().lower())
    return used

# =========================
# LOCAL MODEL INFERENCE
# =========================
SINGLE_PROMPT = """Generate a short topic label (2-5 words, Title Case) for these keywords.
Return ONLY the label, nothing else.

Keywords: {keywords}

Label:"""

def _infer(prompt: str) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=12,
            num_beams=NUM_BEAMS,
            repetition_penalty=1.3,
            early_stopping=True,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def _title_case(label: str) -> str:
    return " ".join(
        w if w.isupper() and len(w) > 1 else w.capitalize()
        for w in label.split()
    )

def call_local(topics_dict, attempt=1):
    print(f"  Running local inference (attempt {attempt}) ...")
    results = {}
    for tid, words in topics_dict.items():
        prompt = SINGLE_PROMPT.format(keywords=", ".join(words))
        label  = _infer(prompt)
        label  = label.split("\n")[0].strip()
        label  = re.sub(r"^[^a-zA-Z]+", "", label)
        if label:
            results[str(tid)] = _title_case(label)
    return results if results else None

# =========================
# DEDUPLICATE
# =========================
def deduplicate(labels: dict, existing: set):
    seen, clean, conflicts = set(existing), {}, []
    for tid, label in labels.items():
        norm = label.strip().lower()
        if norm in seen:
            conflicts.append(tid)
        else:
            seen.add(norm)
            clean[tid] = label.strip()
    return clean, conflicts

# =========================
# MAIN GENERATION LOOP
# =========================
existing_labels = load_existing_labels(OUTPUT_FILE)
print(f"Loaded {len(existing_labels)} existing label(s) from {OUTPUT_FILE}\n")

final_labels = {}
pending      = dict(all_topics)

for attempt in range(1, MAX_RETRIES + 1):
    if not pending:
        break

    all_used = existing_labels | {v.lower() for v in final_labels.values()}
    result   = call_local(pending, attempt=attempt)

    if result is None:
        print(f"  Retrying all {len(pending)} topics ...\n")
        continue

    result = {str(k): v for k, v in result.items()}
    clean, conflicts = deduplicate(result, all_used)
    final_labels.update(clean)

    if conflicts:
        print(f"  ⚠  {len(conflicts)} duplicate(s) — retrying: {conflicts}")
        pending = {int(tid): pending[int(tid)] for tid in conflicts if int(tid) in pending}
    else:
        pending = {}

    missing = [tid for tid in map(str, all_topics.keys()) if tid not in final_labels]
    if missing:
        print(f"  ⚠  {len(missing)} missing — retrying: {missing}")
        for tid in missing:
            pending[int(tid)] = all_topics[int(tid)]

# Hard fallback for anything still unresolved
if pending:
    print(f"\n⚠  Could not resolve {len(pending)} topic(s) — using keyword fallback.")
    for tid in pending:
        fallback = " ".join(w.capitalize() for w in all_topics[tid][:3])
        final_labels[str(tid)] = fallback
        print(f"  Fallback → Topic {tid}: {fallback}")

# =========================
# DISPLAY RESULTS
# =========================
print("\n" + "=" * 55)
print(f"  FINAL LABELS  ({len(final_labels)} topics)")
print("=" * 55)
for tid in sorted(final_labels.keys(), key=lambda x: int(x)):
    print(f"  Topic {int(tid):>3}:  {final_labels[tid]}")
print("=" * 55)

# =========================
# WRITE TO TEXT FILE
# =========================
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
    f.write("\n")
    f.write("=" * 55 + "\n")
    f.write(f"  LDA Topic Labels — generated {timestamp}\n")
    f.write(f"  Model : {LOCAL_LLM}\n")
    f.write(f"  Topics: {len(final_labels)}\n")
    f.write("=" * 55 + "\n\n")

    for tid in sorted(final_labels.keys(), key=lambda x: int(x)):
        label     = final_labels[tid]
        top_words = all_topics.get(int(tid), [])
        f.write(f"Topic {int(tid):>3}: {label}\n")
        f.write(f"  Keywords : {', '.join(top_words)}\n")
        f.write("\n")

    f.write("=" * 55 + "\n")

print(f"\nLabels saved to → {OUTPUT_FILE}")
print("Done.")