#!/usr/bin/env python3
"""
Rebuild the gold datasets whose negatives were unsound, and only those.

Supersedes create_gold_datasets.py for five categories. Two defects motivated
this rebuild; both come from the same root cause -- the converted export maps
"the annotator never answered this question" to False, so unanswered questions
became negatives:

  konkretes_gesetz  149 of 180 test negatives were spans the annotator never
                    evaluated (126 from selectively annotated decisions, 26
                    stopped earlier in the cascade). Negatives here are now
                    restricted to spans that reached the criterion *and* carry
                    a recorded decision, which is recoverable only from the raw
                    Label Studio dump: the postprocessing merge deletes the
                    `bestimmt` field, and every other export on disk is
                    post-merge.

  the four canons   ~89% of negatives were pairs where the argument gate is
                    negative, i.e. the canon question was never asked. Negatives
                    are now drawn only from gate-positive pairs whose canon
                    field holds an explicit "No".

`argument` is rebuilt for a different reason: its negatives are dominated by
slots the range-check transform materialised from a single per-reading
assertion, while 136 pairs carry an individual human judgement. All 136 are
now included and the remainder is filled from the range-check pool.

`nicht_abstrakt` and `nicht_selbst_aufgestellt` are already sound (see
rebuild_reading_criteria.py) and are left untouched.

Sources:
  structure + labels        data/exports/dataset-project-46-2026-05-14-17-12-32.json
  `bestimmt` + provisions   data/exports/raw-labelstudio-export-project-46-2026-07-25.json

The raw dump is frozen deliberately: the live project already holds spans that
postdate the structural export, and mixing the two would silently change pool
sizes. Both sources are joined on the Label Studio region id.

Usage:
    uv run python build_gold_datasets.py [--dry-run]
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPORT_DP = ROOT / "data/exports/dataset-project-46-2026-05-14-17-12-32.json"
EXPORT_RAW = ROOT / "data/exports/raw-labelstudio-export-project-46-2026-07-25.json"
SELECTIVE = ROOT / "data/selective_decisions.json"
OUT = ROOT / "data"

SEED = 42
SPLITS = ["test", "train", "validation"]
TARGETS_DEUTUNG = {"test": (60, 180), "train": (20, 60), "validation": (20, 60)}
TARGETS_ARGUMENT = {"test": (30, 90), "train": (10, 30), "validation": (10, 30)}

DEUTUNG_BEFORE = DEUTUNG_AFTER = 2
KONKRETES_GESETZ_BEFORE = 10
ARG_BEFORE = ARG_AFTER = 2

CANONS = ["wortlaut", "systematik", "geschichte", "zweck"]

# Decisions the expert prompts quote verbatim, per subtask. A decision quoted
# in a subtask's prompt must not supply that subtask's test rows: the prompt
# shows those sentences with their labels, so scoring them measures recall of
# the prompt rather than of the criterion.
#
# Only these five prompts quote the corpus at all; the argument, wortlaut and
# zweck prompts illustrate their criteria with constructed examples. Before
# this map only konkretes_gesetz was constrained, and it named just one of its
# two quoted decisions -- the other four categories were kept out of test by
# luck, and systematik and geschichte were not: BVerfGE57,170 supplied 11 and
# 12 of their test rows respectively, including the three sentences the
# systematik prompt prints as its worked positive example.
PROMPT_EXAMPLE_DECISIONS = {
    "konkretes_gesetz": {"BVerfGE61,126", "cs20090421_2bvc000206"},
    "systematik": {"BVerfGE57,170"},
    "geschichte": {"BVerfGE57,170"},
}


# --- row construction (kept identical to create_gold_datasets.py) ---

def is_evaluated(text):
    if len(text) <= 5:
        return False
    if not re.search(r"[a-zA-ZäöüÄÖÜß]", text):
        return False
    return True


def get_sentence_text(plain_text, s_meta):
    return plain_text[s_meta["start"]:s_meta["end"]].replace("\n", " ")


def get_context_text(decision, target_satz_ids, before, after, markers=None):
    sorted_sentences = sorted(decision["document_structure"]["satz"], key=lambda x: x["satz_id"])
    index_of = {s["satz_id"]: i for i, s in enumerate(sorted_sentences)}
    plain_text = decision["plain_text"]

    idxs = [index_of[sid] for sid in target_satz_ids if sid in index_of]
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


# --- sources ---

def load_bestimmt():
    """region id -> 'Yes' | 'No' | None, from the pre-merge dump."""
    out = {}
    for doc in json.loads(EXPORT_RAW.read_text()):
        for ann in doc.get("annotations", []):
            for r in ann.get("result", []):
                if r.get("from_name") == "bestimmt_moeglicheDeutung" and r.get("type") == "choices":
                    choices = (r.get("value") or {}).get("choices") or []
                    out[r.get("id")] = choices[0] if choices else None
    return out


def load_keine_behauptung():
    """region id -> True where the annotator flagged the sentence as probably
    not an assertion, i.e. a likely verbatim restatement of the statutory text.

    The flag is only in the pre-merge dump. It is carried through to the rows
    rather than used to filter: removing these spans is not affordable, since
    it would take all four canon pools below their targets (wortlaut -3
    positives, geschichte -15, systematik -17 negatives, zweck -13).
    """
    out = {}
    for doc in json.loads(EXPORT_RAW.read_text()):
        for ann in doc.get("annotations", []):
            for r in ann.get("result", []):
                if r.get("from_name") == "vermutlich_keine_behauptung_moeglicheDeutung":
                    choices = (r.get("value") or {}).get("choices") or []
                    out[r.get("id")] = choices[:1] == ["Yes"]
    return out


def load_norms():
    """region id -> [provision, ...], from the pre-merge dump.

    Label Studio stores a TextArea's submissions as a list, one entry per line
    the annotator entered. Both postprocessing stages destroy that structure:
    the bestimmt merge joins the entries with an empty separator
    (`"".join(text_list)`), and the dataset converter then keeps only
    `texts[0]`. A reading over three provisions therefore reaches
    `konkrete_bezugnahme` as one unsplittable blob, which no prediction can
    match -- so the gold is read here from the frozen dump instead, where the
    list is still intact.

    The criterion admits several provisions: "Falls eine den Anforderungen
    entsprechende Gesetzesbestimmung vorliegt, nenne die(se)
    Gesetzesbestimmung(en) als Liste."
    """
    out = {}
    for doc in json.loads(EXPORT_RAW.read_text()):
        for ann in doc.get("annotations", []):
            for r in ann.get("result", []):
                if r.get("from_name") == "konkretes_gesetz_moeglicheDeutung" and r.get("type") == "textarea":
                    texts = (r.get("value") or {}).get("text") or []
                    out[r.get("id")] = [t.strip() for t in texts if t.strip()]
    return out


def build_deutung_entries(data, selective, bestimmt, norms, keine_behauptung):
    """konkretes_gesetz pool: (entry, is_positive, decision_name)."""
    entries = []
    counts = Counter()
    for decision in data:
        name = decision["decision_name"]
        exhaustive = name not in selective
        sentence_map = {s["satz_id"]: s for s in decision["document_structure"]["satz"]}
        plain_text = decision["plain_text"]

        for d in decision.get("potential_deutungen", []):
            satz_id = d["satz_id"]
            if satz_id not in sentence_map:
                continue
            s_meta = sentence_map[satz_id]
            s_text = get_sentence_text(plain_text, s_meta)
            # Sentence-boundary detection emits section headings ("II.", "B.-I.")
            # as sentences. They are not classifiable units -- `is_evaluated` is
            # what marks them, and the pipeline drops them before any classifier
            # sees them -- so they do not belong in the benchmark either.
            if not is_evaluated(s_text):
                counts["skipped_not_evaluable"] += 1
                continue

            norm = norms.get(d["id"], [])
            positive = bool(norm)
            negative_kind = None

            if not positive:
                # A negative must be a recorded decision: the span reached the
                # criterion and `bestimmt` was answered either way.
                reached = exhaustive and d.get("abstrakt") is True and d.get("selbst_aufgestellt") is True
                if not reached:
                    counts["skipped_not_reached"] += 1
                    continue
                answer = bestimmt.get(d["id"])
                if answer not in ("Yes", "No"):
                    counts["skipped_bestimmt_unanswered"] += 1
                    continue
                negative_kind = "kein_bestimmter_inhalt" if answer == "No" else "keine_konkrete_gesetzesbestimmung"

            markers = {satz_id: ("<deutung>", "</deutung>")}
            row = {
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
                "is_deutung": False,
                "text_with_context": get_context_text(
                    decision, [satz_id], DEUTUNG_BEFORE, DEUTUNG_AFTER, markers),
                "text_with_context_konkretes_gesetz": get_context_text(
                    decision, [satz_id], KONKRETES_GESETZ_BEFORE, DEUTUNG_AFTER, markers),
                "norm": list(norm),
                "negative_kind": negative_kind,
                "vermutlich_keine_behauptung": bool(keine_behauptung.get(d["id"], False)),
            }
            observed = {
                "abstrakt": 1 if d.get("abstrakt") is True else 0,
                "selbst_aufgestellt": 1 if d.get("selbst_aufgestellt") is True else 0,
                "konkretes_gesetz": row["norm"],
                "reasoning": d.get("konkrete_bezugnahme_reasoning") or "",
            }
            entries.append(({"id": 0, "row": row, "observed": observed}, positive, name))
            counts["kept_pos" if positive else "kept_neg"] += 1
    return entries, counts


def build_argument_pairs(data, norms):
    """One record per (reading, candidate) pair, deduplicated on the pair key.

    A manual annotation whose span boundaries differ slightly from the sentence
    boundaries escapes the range-check transform's positional dedup, which then
    adds a contradicting auto-filled negative for the same slot. The individual
    judgement wins.
    """
    pairs = {}
    collisions = []
    for decision in data:
        name = decision["decision_name"]
        sentence_map = {s["satz_id"]: s for s in decision["document_structure"]["satz"]}
        plain_text = decision["plain_text"]
        deutung_map = {d["id"]: d for d in decision.get("potential_deutungen", [])}

        for arg in decision.get("potential_arguments", []):
            deutung = deutung_map.get(arg.get("deutung_id"))
            if deutung is None:
                continue
            d_satz_id, a_satz_id = deutung["satz_id"], arg["satz_id"]
            if d_satz_id not in sentence_map or a_satz_id not in sentence_map:
                continue

            # The pair is only meaningful if the sentence it hangs off really is
            # a reading, i.e. cleared every criterion of the cascade. That held
            # for all sampled rows before, but by annotation discipline rather
            # than by construction -- correcting a single reading's gold was
            # enough to leave its pairs pointing at a non-reading with an empty
            # `norm`. Enforce it here instead.
            d_norm = norms.get(deutung["id"], [])
            if not (deutung.get("abstrakt") is True
                    and deutung.get("selbst_aufgestellt") is True
                    and d_norm):
                continue

            key = (name, arg["deutung_id"], arg["start"])
            individual = arg.get("annotation_method") == "individually"
            if key in pairs:
                collisions.append(key)
                if not individual:
                    continue  # keep the individually judged record

            d_s_meta, a_s_meta = sentence_map[d_satz_id], sentence_map[a_satz_id]
            d_text = get_sentence_text(plain_text, d_s_meta)
            a_text = get_sentence_text(plain_text, a_s_meta)
            if not is_evaluated(a_text):
                continue  # section heading picked up as a candidate sentence

            markers = {
                d_satz_id: ("<deutung>", "</deutung>"),
                a_satz_id: ("<potential_argument>", "</potential_argument>"),
            }
            if d_satz_id == a_satz_id:
                markers = {d_satz_id: ("<deutung><potential_argument>", "</potential_argument></deutung>")}

            row = {
                "decision_name": name,
                "deutung_id": arg["deutung_id"],
                "ebene1nr_deutung": d_s_meta.get("ebene1nr"),
                "absatz_id_deutung": d_s_meta.get("absatzID"),
                "deutung_sentence": d_text,
                "argument_sentence": a_text,
                "argument_start_index": a_s_meta["start"],
                "argument_end_index": a_s_meta["end"],
                "ebene1nr_argument": a_s_meta.get("ebene1nr"),
                "absatz_id_argument": a_s_meta.get("absatzID"),
                "relative_position": a_satz_id - d_satz_id,
                "text_with_context": get_context_text(
                    decision, [d_satz_id, a_satz_id], ARG_BEFORE, ARG_AFTER, markers),
                "norm": list(d_norm),
            }
            observed = {
                c: 1 if (arg.get(c) or {}).get("present") else 0 for c in CANONS
            }
            observed["argument"] = 1 if (arg.get("general_argument") or {}).get("present") else 0
            pairs[key] = {
                "row": row,
                "observed": observed,
                "raw": arg,
                "individual": individual,
                "decision": name,
            }
    return pairs, collisions


# --- decision-disjoint partition ---

def find_partition(per_decision, targets, forbid_test=frozenset(), cap_key=None,
                   floors=None, tries=300000, seed=SEED):
    """Assign whole decisions to test/train/validation.

    per_decision: name -> dict(pos=, neg=, [cap=], [floor keys=])
    cap_key:      if given, that per-decision count must also fit inside the
                  split's negative target (used to force every individually
                  judged argument negative into the benchmark).
    floors:       {split: {key: minimum}} -- extra per-decision counters each
                  split must be able to supply. Used to keep the two
                  konkretes_gesetz negative kinds proportional; without it the
                  kinds cluster, because the rarer one lives in four decisions.
    Returns the assignment maximising the smallest slack across splits.
    """
    rng = random.Random(seed)
    names = sorted(per_decision)
    floor_keys = sorted({k for f in (floors or {}).values() for k in f})
    best = None
    for _ in range(tries):
        assign = {n: rng.randrange(3) for n in names}
        for n in forbid_test:
            if n in assign and assign[n] == 0:
                assign[n] = rng.choice([1, 2])
        pos = [0, 0, 0]
        neg = [0, 0, 0]
        cap = [0, 0, 0]
        counters = {fk: [0, 0, 0] for fk in floor_keys}
        for n, k in assign.items():
            pos[k] += per_decision[n]["pos"]
            neg[k] += per_decision[n]["neg"]
            if cap_key:
                cap[k] += per_decision[n][cap_key]
            for fk in floor_keys:
                counters[fk][k] += per_decision[n].get(fk, 0)
        ok = True
        slack = 10**9
        for k, s in enumerate(SPLITS):
            tp, tn = targets[s]
            if pos[k] < tp or neg[k] < tn or (cap_key and cap[k] > tn):
                ok = False
                break
            if floors and any(counters[fk][k] < floors[s].get(fk, 0) for fk in floor_keys):
                ok = False
                break
            slack = min(slack, pos[k] - tp, neg[k] - tn)
        if ok and (best is None or slack > best[0]):
            best = (slack, dict(assign))
    if best is None:
        raise RuntimeError("no feasible decision-disjoint partition")
    return {SPLITS[k]: sorted(n for n, a in best[1].items() if a == k) for k in range(3)}


def take(pool, n, rng, priority=None):
    """Deterministic sample of n entries; `priority` entries are taken first."""
    pool = sorted(pool, key=lambda e: (e["row"]["decision_name"], json.dumps(e["row"], sort_keys=True)))
    if priority is not None:
        first = [e for e in pool if priority(e)]
        rest = [e for e in pool if not priority(e)]
        rng.shuffle(first)
        rng.shuffle(rest)
        ordered = first + rest
    else:
        ordered = list(pool)
        rng.shuffle(ordered)
    return ordered[:n]


def write_category(name, base_folder, splits_data, dry_run):
    combined = [e for s in SPLITS for e in splits_data[s]]
    rng = random.Random(SEED)
    rng.shuffle(combined)
    outputs = {
        "full": (f"eval_{name}.json", combined),
        "test": (f"{name}_test_set.json", splits_data["test"]),
        "train": (f"{name}_train_set.json", splits_data["train"]),
        "validation": (f"{name}_validation_set.json", splits_data["validation"]),
    }
    for split_name, (filename, rows) in outputs.items():
        for i, entry in enumerate(rows):
            entry["id"] = i + 1
        target_dir = OUT / base_folder / split_name
        if dry_run:
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / filename).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  wrote full({len(combined)}) train({len(splits_data['train'])}) "
          f"validation({len(splits_data['validation'])}) test({len(splits_data['test'])})"
          + ("  [dry run]" if dry_run else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report pools and splits, write nothing")
    args = ap.parse_args()

    data = json.loads(EXPORT_DP.read_text())
    selective = set(json.loads(SELECTIVE.read_text()))
    bestimmt = load_bestimmt()
    norms = load_norms()
    keine_behauptung = load_keine_behauptung()
    multi = sum(1 for v in norms.values() if len(v) > 1)
    print(f"sources: {EXPORT_DP.name}\n         {EXPORT_RAW.name} "
          f"({len(bestimmt)} bestimmt answers, {len(norms)} provision fields, "
          f"{multi} of them naming several provisions)\n")

    # ---------------- konkretes_gesetz ----------------
    entries, counts = build_deutung_entries(data, selective, bestimmt, norms, keine_behauptung)
    pos = [e for e, p, _ in entries if p]
    neg = [e for e, p, _ in entries if not p]
    kinds = Counter(e["row"]["negative_kind"] for e in neg)
    print("konkretes_gesetz")
    print(f"  pool: {len(pos)} positive / {len(neg)} negative  "
          f"(skipped: {counts['skipped_not_reached']} never reached, "
          f"{counts['skipped_bestimmt_unanswered']} bestimmt unanswered, "
          f"{counts['skipped_not_evaluable']} not evaluable)")
    print(f"  negative_kind: {dict(kinds)}")

    # The two negative kinds answer different halves of the criterion, and they
    # are not interchangeable as training signal. Left to the decision-disjoint
    # draw they clustered badly -- the rarer kind lives in four decisions, and
    # train ended up with 3 of 60 against 42 of 180 in test, so an optimizer
    # tuned on train barely met the "names no provision at all" case. Hold both
    # kinds at their pool proportion in every split.
    kind_targets = {}
    for s in SPLITS:
        tn = TARGETS_DEUTUNG[s][1]
        rare = round(tn * kinds["keine_konkrete_gesetzesbestimmung"] / len(neg))
        kind_targets[s] = {"keine_konkrete_gesetzesbestimmung": rare,
                           "kein_bestimmter_inhalt": tn - rare}

    per_decision = defaultdict(lambda: {"pos": 0, "neg": 0,
                                        "kein_bestimmter_inhalt": 0,
                                        "keine_konkrete_gesetzesbestimmung": 0})
    for e, p, name in entries:
        per_decision[name]["pos" if p else "neg"] += 1
        if not p:
            per_decision[name][e["row"]["negative_kind"]] += 1
    partition = find_partition(dict(per_decision), TARGETS_DEUTUNG,
                               forbid_test=PROMPT_EXAMPLE_DECISIONS["konkretes_gesetz"],
                               floors=kind_targets)
    rng = random.Random(SEED)
    splits_data = {}
    for s in SPLITS:
        tp, tn = TARGETS_DEUTUNG[s]
        decs = set(partition[s])
        chosen = take([e for e in pos if e["row"]["decision_name"] in decs], tp, rng)
        for kind, want in sorted(kind_targets[s].items()):
            chosen += take([e for e in neg if e["row"]["decision_name"] in decs
                            and e["row"]["negative_kind"] == kind], want, rng)
        splits_data[s] = chosen
        rng.shuffle(splits_data[s])
        got = Counter(e["row"]["negative_kind"] for e in splits_data[s] if e["row"]["negative_kind"])
        assert sum(got.values()) == tn and got == Counter(kind_targets[s])
        print(f"  {s:11s} {len(decs):2d} decisions -> {tp}p/{tn}n "
              f"({got['kein_bestimmter_inhalt']} kein_bestimmter_inhalt / "
              f"{got['keine_konkrete_gesetzesbestimmung']} keine_konkrete_gesetzesbestimmung)")
    assert not (set(partition["test"]) & PROMPT_EXAMPLE_DECISIONS["konkretes_gesetz"])
    write_category("konkretes_gesetz", "deutungen", splits_data, args.dry_run)

    # ---------------- arguments ----------------
    pairs, collisions = build_argument_pairs(data, norms)
    print(f"\nargument pairs: {len(pairs)} unique keys, {len(collisions)} collision(s) resolved "
          f"in favour of the individual judgement")

    for category in ["argument"] + CANONS:
        print(f"\n{category}")
        if category == "argument":
            pool_pos = [p for p in pairs.values() if p["observed"]["argument"] == 1]
            pool_neg = [p for p in pairs.values() if p["observed"]["argument"] == 0]
            priority = lambda e: e.get("_individual", False)
        else:
            gate = [p for p in pairs.values() if p["observed"]["argument"] == 1]
            pool_pos = [p for p in gate if (p["raw"].get(category) or {}).get("present") is True]
            pool_neg = [p for p in gate
                        if p["raw"].get(category) is not None
                        and (p["raw"][category] or {}).get("present") is False]
            priority = None

        def to_entry(p, category=category):
            observed = dict(p["observed"])
            observed["reasoning"] = (
                (p["raw"].get("general_argument") or {}).get("reasoning", "") if category == "argument"
                else (p["raw"].get(category) or {}).get("reasoning", "")) or ""
            entry = {"id": 0, "row": p["row"], "observed": observed}
            entry["_individual"] = p["individual"]
            return entry

        pos_e = [to_entry(p) for p in pool_pos]
        neg_e = [to_entry(p) for p in pool_neg]
        n_ind = sum(1 for e in neg_e if e["_individual"])
        print(f"  pool: {len(pos_e)} positive / {len(neg_e)} negative"
              + (f" (of which {n_ind} individually judged)" if category == "argument" else ""))

        per_decision = defaultdict(lambda: {"pos": 0, "neg": 0, "ind": 0})
        for e in pos_e:
            per_decision[e["row"]["decision_name"]]["pos"] += 1
        for e in neg_e:
            per_decision[e["row"]["decision_name"]]["neg"] += 1
            if e["_individual"]:
                per_decision[e["row"]["decision_name"]]["ind"] += 1
        forbid = PROMPT_EXAMPLE_DECISIONS.get(category, frozenset())
        partition = find_partition(dict(per_decision), TARGETS_ARGUMENT,
                                   forbid_test=forbid,
                                   cap_key="ind" if category == "argument" else None)
        assert not (set(partition["test"]) & forbid)

        rng = random.Random(SEED)
        splits_data = {}
        for s in SPLITS:
            tp, tn = TARGETS_ARGUMENT[s]
            decs = set(partition[s])
            chosen_pos = take([e for e in pos_e if e["row"]["decision_name"] in decs], tp, rng)
            chosen_neg = take([e for e in neg_e if e["row"]["decision_name"] in decs], tn, rng,
                              priority=priority)
            splits_data[s] = chosen_pos + chosen_neg
            rng.shuffle(splits_data[s])
            extra = ""
            if category == "argument":
                extra = f", {sum(1 for e in chosen_neg if e['_individual'])} individually judged negatives"
            print(f"  {s:11s} {len(decs):2d} decisions -> {tp}p/{tn}n{extra}")

        for s in SPLITS:
            for e in splits_data[s]:
                e.pop("_individual", None)
        write_category(category, "arguments", splits_data, args.dry_run)


if __name__ == "__main__":
    main()
