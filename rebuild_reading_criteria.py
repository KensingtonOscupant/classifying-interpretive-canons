#!/usr/bin/env python3
"""
Rebuild the two reading-criteria datasets with flipped label polarity.

Why: at the original polarity the 1:3 design puts the naturally *rare* class in
the negative slot, which needs 300 instances. Only 108 exist for
selbst_aufgestellt, which is why the previous rebuild reached into the
selectively annotated decisions and had an LLM label spans no human reviewed.
Flipping the polarity moves the rare class into the positive slot (needs 100),
and both criteria become sourceable from the exhaustive set alone:

    nicht_abstrakt            positive = "No" to abstrakt            353 avail / 100 needed
                              negative = "Yes" to abstrakt           829 avail / 300 needed
    nicht_selbst_aufgestellt  positive = "No" to selbst_aufgestellt  108 avail / 100 needed
                              negative = "Yes" to selbst_aufgestellt 717 avail / 300 needed

Labels come from the LabelStudio export (human), joined by span id to the
dataset-project export for real sentence metadata and sentence-window context.
Only the 15 exhaustively annotated decisions are used. Splits are
decision-disjoint at 60/20/20.

Each row carries BOTH encodings -- the original `abstrakt` /
`selbst_aufgestellt` and the flipped `nicht_abstrakt` /
`nicht_selbst_aufgestellt` -- so that scoring either polarity needs no
regeneration.

Outputs (overwritten in place; the legacy abstrakt/selbst_aufgestellt files are
a different criterion name and stay untouched):
  data/deutungen/full/eval_{crit}.json
  data/deutungen/{train,validation,test}/{crit}_{split}_set.json

The script is deterministic at SEED, so re-running reproduces its output
byte-for-byte unless the inputs or the selection rules changed. It is part of
the regular rebuild flow rather than a one-shot, which is why it no longer
refuses to overwrite.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from build_gold_datasets import load_norms

BASE = Path(__file__).parent
EXPORT_DP = BASE / "data/exports/dataset-project-46-2026-05-14-17-12-32.json"
EXPORT_LS = BASE / "data/exports/postprocessing-export-project-46-2026-05-14-17-12-32.json"
SELECTIVE = BASE / "data/selective_decisions.json"
OUT_DIR = BASE / "data/deutungen"

# flipped criterion -> (LabelStudio choice field, original observed key)
CRITERIA = {
    "nicht_abstrakt": ("abstrakt_moeglicheDeutung", "abstrakt"),
    "nicht_selbst_aufgestellt": ("selbst_aufgestellt_moeglicheDeutung", "selbst_aufgestellt"),
}

# Decisions the expert prompt for each criterion quotes verbatim. They are kept
# out of that criterion's test split, so a test score cannot be inflated by
# sentences the prompt already shows with their labels. Both criteria currently
# land these in train/validation anyway, but only by chance; see the equivalent
# map in build_gold_datasets.py.
KEINE_BEHAUPTUNG_FIELD = "vermutlich_keine_behauptung_moeglicheDeutung"

PROMPT_EXAMPLE_DECISIONS = {
    "nicht_abstrakt": {"BVerfGE57,170", "BVerfGE61,126", "BVerfGE62,338"},
    "nicht_selbst_aufgestellt": {"BVerfGE57,170"},
}

POS_COUNT, NEG_COUNT = 100, 300
# (positives, negatives) per split; 60/20/20 of the totals above
TARGETS = {"test": (60, 180), "train": (20, 60), "validation": (20, 60)}
SPLIT_ORDER = ["test", "train", "validation"]

DEUTUNG_BEFORE = DEUTUNG_AFTER = 2   # matches create_gold_datasets.py defaults
KONKRETES_GESETZ_BEFORE = 10
SEED = 42


# --- helpers lifted from create_gold_datasets.py so the schema stays identical ---

def is_evaluated(text):
    if len(text) <= 5:
        return False
    if not re.search(r"[a-zA-ZäöüÄÖÜß]", text):
        return False
    return True


def get_sentence_text(plain_text, s_meta):
    return plain_text[s_meta["start"]:s_meta["end"]].replace("\n", " ")


def get_context_text(decision, target_satz_ids, before, after, markers=None):
    sentences_list = decision["document_structure"]["satz"]
    sorted_sentences = sorted(sentences_list, key=lambda x: x["satz_id"])
    sentence_map = {s["satz_id"]: i for i, s in enumerate(sorted_sentences)}
    plain_text = decision["plain_text"]

    idxs = [sentence_map[sid] for sid in target_satz_ids if sid in sentence_map]
    start_idx = max(0, min(idxs) - before)
    end_idx = min(len(sorted_sentences) - 1, max(idxs) + after)

    parts = []
    for i in range(start_idx, end_idx + 1):
        s_meta = sorted_sentences[i]
        sid = s_meta["satz_id"]
        s_text = get_sentence_text(plain_text, s_meta)
        if markers and sid in markers:
            open_m, close_m = markers[sid]
            s_text = f"{open_m}{s_text}{close_m}"
        parts.append(s_text)
    return " ".join(parts)


# --- loading ---

def load_human_labels():
    """span_id -> {criterion_field: 'Yes'|'No'|None} straight from LabelStudio.

    Also collects `vermutlich_keine_behauptung`, the annotator's flag for a
    sentence that is probably a verbatim restatement rather than an assertion.
    It is carried into the rows, not used to filter -- see load_keine_behauptung
    in build_gold_datasets.py for why removing those spans is not affordable.
    """
    docs = json.loads(EXPORT_LS.read_text())
    labels = defaultdict(dict)
    span_ids = set()
    for doc in docs:
        for ann in doc.get("annotations", []):
            for r in ann.get("result", []):
                sid, fn, val = r.get("id"), r.get("from_name"), r.get("value", {})
                if not sid:
                    continue
                if fn == "label" and "moeglicheDeutung" in (val.get("labels") or []):
                    span_ids.add(sid)
                elif fn == KEINE_BEHAUPTUNG_FIELD:
                    labels[sid][fn] = (val.get("choices") or [])[:1] == ["Yes"]
                elif fn in (f for f, _ in CRITERIA.values()):
                    choices = val.get("choices") or []
                    labels[sid][fn] = choices[0] if choices else None
    return labels, span_ids


def load_spans(exhaustive_only=True):
    """span_id -> fully built row, using real sentence metadata."""
    data = json.loads(EXPORT_DP.read_text())
    selective = set(json.loads(SELECTIVE.read_text()))
    # Same source as build_gold_datasets: the merged export collapses a
    # multi-provision answer into one unsplittable string, so a reading would
    # otherwise carry three provisions here and a single blob there.
    norms = load_norms()
    spans = {}
    for decision in data:
        name = decision["decision_name"]
        if exhaustive_only and name in selective:
            continue
        sentence_map = {s["satz_id"]: s for s in decision["document_structure"]["satz"]}
        plain_text = decision["plain_text"]
        for d in decision.get("potential_deutungen", []):
            satz_id = d["satz_id"]
            if satz_id not in sentence_map:
                continue
            s_meta = sentence_map[satz_id]
            s_text = get_sentence_text(plain_text, s_meta)
            # Section headings ("II.", "B.-I.") reach us as sentences from the
            # boundary detector. They carry a trivially correct nicht_abstrakt
            # positive, so leaving them in inflates that subtask; `is_evaluated`
            # is the flag that marks them and the pipeline drops them upstream.
            if not is_evaluated(s_text):
                continue
            markers = {satz_id: ("<deutung>", "</deutung>")}
            kb = norms.get(d["id"], [])
            spans[d["id"]] = {
                "decision_name": name,
                "row": {
                    "decision_name": name,
                    "ebene1nr": s_meta.get("ebene1nr"),
                    "absatz_id": s_meta.get("absatzID"),
                    "sentence_id": satz_id,
                    "start_index": s_meta["start"],
                    "end_index": s_meta["end"],
                    "tbeg": s_meta.get("tbeg"),
                    "score": s_meta.get("score", 0.0),
                    "text": s_text,
                    "should_be_evaluated": is_evaluated(s_text),
                    "deutung_id": d["id"],
                    "is_deutung": d.get("abstrakt") is True,
                    "text_with_context": get_context_text(
                        decision, [satz_id], DEUTUNG_BEFORE, DEUTUNG_AFTER, markers),
                    "text_with_context_konkretes_gesetz": get_context_text(
                        decision, [satz_id], KONKRETES_GESETZ_BEFORE, DEUTUNG_AFTER, markers),
                    "norm": list(kb),
                },
                "reasoning": {
                    "abstrakt": d.get("abstrakt_reasoning") or "",
                    "selbst_aufgestellt": d.get("selbst_aufgestellt_reasoning") or "",
                },
                "norm": list(kb),
            }
    return spans


# --- decision-disjoint partition ---

def find_partition(per_decision, forbid_test=frozenset()):
    """Assign whole decisions to test/train/validation so every split can meet
    its (pos, neg) target. Deterministic: enumerates with pruning, then picks
    the partition maximising the smallest positive slack (the binding class).

    Decisions in `forbid_test` are never assigned to test."""
    decisions = sorted(per_decision, key=lambda d: (-per_decision[d][0], d))
    n = len(decisions)
    suffix_pos = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_pos[i] = suffix_pos[i + 1] + per_decision[decisions[i]][0]

    best, best_key = None, None

    def recurse(i, pos, neg, assign):
        nonlocal best, best_key
        if i == n:
            if all(pos[k] >= TARGETS[s][0] and neg[k] >= TARGETS[s][1]
                   for k, s in enumerate(SPLIT_ORDER)):
                key = (min(pos[k] - TARGETS[s][0] for k, s in enumerate(SPLIT_ORDER)),
                       min(neg[k] - TARGETS[s][1] for k, s in enumerate(SPLIT_ORDER)))
                if best_key is None or key > best_key:
                    best_key, best = key, list(assign)
            return
        # prune: can the remaining decisions still cover every positive deficit?
        deficit = sum(max(0, TARGETS[s][0] - pos[k]) for k, s in enumerate(SPLIT_ORDER))
        if deficit > suffix_pos[i]:
            return
        p, g = per_decision[decisions[i]]
        allowed = (1, 2) if decisions[i] in forbid_test else (0, 1, 2)
        for k in allowed:
            pos[k] += p
            neg[k] += g
            assign.append(k)
            recurse(i + 1, pos, neg, assign)
            assign.pop()
            pos[k] -= p
            neg[k] -= g

    recurse(0, [0, 0, 0], [0, 0, 0], [])
    if best is None:
        raise RuntimeError("no feasible decision-disjoint partition")
    return {SPLIT_ORDER[k]: [d for d, a in zip(decisions, best) if a == k] for k in range(3)}


# --- build ---

def build(criterion, ls_field, base_key, labels, spans):
    pos_by_dec, neg_by_dec = defaultdict(list), defaultdict(list)
    for span_id, span in spans.items():
        answer = labels.get(span_id, {}).get(ls_field)
        if answer not in ("Yes", "No"):
            continue  # never reviewed for this criterion -> not a usable instance
        # FLIPPED: human "No" to the base criterion is a positive here
        (pos_by_dec if answer == "No" else neg_by_dec)[span["decision_name"]].append(
            (span_id, span, answer))

    per_decision = {d: (len(pos_by_dec[d]), len(neg_by_dec[d]))
                    for d in set(pos_by_dec) | set(neg_by_dec)}
    total_p = sum(v[0] for v in per_decision.values())
    total_n = sum(v[1] for v in per_decision.values())
    print(f"\n=== {criterion} (positive = human answered 'No' to {base_key}) ===")
    print(f"  exhaustive pool: {total_p} pos / {total_n} neg "
          f"(natural {total_p/(total_p+total_n):.1%} positive)")
    print(f"  need {POS_COUNT} pos / {NEG_COUNT} neg")

    forbid = PROMPT_EXAMPLE_DECISIONS.get(criterion, frozenset())
    partition = find_partition(per_decision, forbid_test=forbid)
    assert not (set(partition["test"]) & forbid)
    rng = random.Random(SEED)
    splits = {}
    for split in SPLIT_ORDER:
        want_p, want_n = TARGETS[split]
        pool_p = [e for d in partition[split] for e in pos_by_dec[d]]
        pool_n = [e for d in partition[split] for e in neg_by_dec[d]]
        pool_p.sort(key=lambda e: e[0])
        pool_n.sort(key=lambda e: e[0])
        print(f"  {split:11s} {len(partition[split])} decisions, "
              f"pool {len(pool_p):3d}p/{len(pool_n):3d}n -> take {want_p}p/{want_n}n "
              f"(slack {len(pool_p)-want_p:+d}p/{len(pool_n)-want_n:+d}n)")
        chosen = rng.sample(pool_p, want_p) + rng.sample(pool_n, want_n)
        rng.shuffle(chosen)
        splits[split] = [make_row(i, e, labels) for i, e in enumerate(chosen, start=1)]

    combined = [r for s in SPLIT_ORDER for r in splits[s]]
    rng.shuffle(combined)
    for i, r in enumerate(combined, start=1):
        r["id"] = i
    splits["full"] = combined
    return splits


def make_row(row_id, entry, labels):
    """Carry every reading criterion this span was actually reviewed on.

    A criterion the annotator never reached stays `null` rather than 0 --
    selbst_aufgestellt in particular is only ever annotated on abstrakt=Yes
    spans, so defaulting it to 0 would silently manufacture negatives (the
    failure mode fixed in 95246f7)."""
    span_id, span, _ = entry
    answers = labels.get(span_id, {})
    row = dict(span["row"])  # copy: `spans` is shared across both criteria
    row["vermutlich_keine_behauptung"] = bool(answers.get(KEINE_BEHAUPTUNG_FIELD, False))
    observed = {"konkretes_gesetz": span["norm"]}
    reasoning = []
    for criterion, (ls_field, base_key) in CRITERIA.items():
        answer = answers.get(ls_field)
        if answer not in ("Yes", "No"):
            observed[base_key] = None
            observed[criterion] = None
            continue
        observed[base_key] = 1 if answer == "Yes" else 0
        observed[criterion] = 1 - observed[base_key]
        note = span["reasoning"].get(base_key, "")
        if note:
            reasoning.append(f"[{base_key}] {note}")
    observed["reasoning"] = " ".join(reasoning)
    return {"id": row_id, "row": row, "observed": observed}


def write(criterion, splits):
    names = {
        "full": ("full", f"eval_{criterion}.json"),
        "test": ("test", f"{criterion}_test_set.json"),
        "train": ("train", f"{criterion}_train_set.json"),
        "validation": ("validation", f"{criterion}_validation_set.json"),
    }
    for split, rows in splits.items():
        folder, filename = names[split]
        target_dir = OUT_DIR / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        pos = sum(1 for r in rows if r["observed"][criterion] == 1)
        print(f"    wrote {path.relative_to(BASE)}  ({len(rows)} rows: {pos} pos / {len(rows)-pos} neg)")


def main():
    labels, _ = load_human_labels()
    spans = load_spans(exhaustive_only=True)
    print(f"exhaustive candidate spans with real sentence metadata: {len(spans)}")
    for criterion, (ls_field, base_key) in CRITERIA.items():
        splits = build(criterion, ls_field, base_key, labels, spans)
        write(criterion, splits)


if __name__ == "__main__":
    main()
