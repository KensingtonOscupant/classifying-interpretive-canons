#!/usr/bin/env python3
"""
Regenerate the released benchmark from source, verify it, and assemble the two
complementary release forms described in the paper.

The dataset is released in two forms (paper, Release paragraph):

  instance-level   one record per (subtask, candidate) pair, grouped into the
                   eight subtask files, each with train/validation/test splits.
                   This is the benchmark the results are computed on.

  decision-level   one record per fully (exhaustively) annotated decision: the
                   plain text, the L.L.Con paragraph/sentence structure, and
                   every annotation as character offsets. Intended for
                   end-to-end pipeline evaluation over a whole decision. Only
                   the 15 exhaustively annotated decisions are included, since
                   the 13 selectively annotated ones do not label every
                   sentence and their unannotated sentences are not negatives.

The instance-level form is produced by the two audited from-source builders
(build_gold_datasets.py, rebuild_reading_criteria.py); this script runs them,
verifies the rebuild reproduces the committed release via `git diff`, validates
format/split-sizes/decision-disjointness, and assembles the release tree. The
decision-level form is built here directly from the frozen exports, correcting
the statutory-reference field (the structural export joins multi-provision lists
into one unsplittable blob) and restoring `bestimmt` from the raw dump.

Usage:
    uv run python generate_datasets.py                 # rebuild, verify, assemble both forms
    uv run python generate_datasets.py --no-rebuild    # verify/assemble current data/
    uv run python generate_datasets.py --out my_dir    # release tree location
    uv run python generate_datasets.py --skip-verify   # don't run the git check
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPORT_DP = DATA / "exports/dataset-project-46-2026-05-14-17-12-32.json"
SELECTIVE = DATA / "selective_decisions.json"

BUILDERS = ["build_gold_datasets.py", "rebuild_reading_criteria.py"]

# The eight subtasks reported in the paper, grouped by the two subtask families.
PAPER_SUBTASKS = {
    "arguments": ["argument", "wortlaut", "systematik", "geschichte", "zweck"],
    "deutungen": ["nicht_abstrakt", "nicht_selbst_aufgestellt", "konkretes_gesetz"],
}
SPLITS = ["train", "validation", "test"]


def run_builders(python: str) -> None:
    for builder in BUILDERS:
        print(f"\n=== regenerating from source: {builder} ===")
        subprocess.run([python, str(ROOT / builder)], cwd=ROOT, check=True)


def verify_reproduces_release() -> bool:
    """The committed data/ is the release; a faithful rebuild leaves no diff."""
    res = subprocess.run(
        ["git", "diff", "--stat", "--", "data/arguments", "data/deutungen"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if res.stdout.strip():
        print("\n[verify] rebuild does NOT match the committed release:")
        print(res.stdout)
        return False
    print("\n[verify] rebuild reproduces the committed release exactly (no git diff).")
    return True


def split_path(dataset: str, subtask: str, split: str) -> Path:
    return DATA / dataset / split / f"{subtask}_{split}_set.json"


def validate(dataset: str, subtask: str) -> dict:
    """Format, split sizes, and decision-level disjointness across splits."""
    per_split_decisions, sizes = {}, {}
    for split in SPLITS:
        rows = json.loads(split_path(dataset, subtask, split).read_text())
        assert isinstance(rows, list) and rows, f"{subtask}/{split} empty"
        for r in rows:
            assert set(r) >= {"id", "row", "observed"}, f"{subtask}/{split} bad keys"
            assert "decision_name" in r["row"], f"{subtask}/{split} no decision_name"
        sizes[split] = len(rows)
        per_split_decisions[split] = {r["row"]["decision_name"] for r in rows}
    tr, va, te = (per_split_decisions[s] for s in SPLITS)
    leakage = (tr & va) | (tr & te) | (va & te)
    assert not leakage, f"{subtask}: decisions shared across splits: {sorted(leakage)}"
    return sizes


def assemble_instances(out: Path) -> dict:
    """instance-level: the eight subtask files, under out/instances/."""
    manifest = {}
    print("\n--- instance-level (eight subtask files) ---")
    for dataset, subtasks in PAPER_SUBTASKS.items():
        manifest[dataset] = {}
        for subtask in subtasks:
            sizes = validate(dataset, subtask)
            dst = out / "instances" / dataset / subtask
            dst.mkdir(parents=True, exist_ok=True)
            for split in SPLITS:
                rows = json.loads(split_path(dataset, subtask, split).read_text())
                (dst / f"{split}.json").write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest[dataset][subtask] = sizes
            print(f"  {dataset}/{subtask:26} train={sizes['train']:>3} "
                  f"validation={sizes['validation']:>3} test={sizes['test']:>3}")
    return manifest


def build_decisions(out: Path) -> int:
    """decision-level: the 15 exhaustive decisions with corrected annotations."""
    import build_gold_datasets as bgd  # reuse the audited raw-dump loaders
    export = json.loads(EXPORT_DP.read_text())
    selective = set(json.loads(SELECTIVE.read_text()))
    norms, bestimmt, keine = bgd.load_norms(), bgd.load_bestimmt(), bgd.load_keine_behauptung()

    def tristate(v):
        return True if v == "Yes" else False if v == "No" else None

    records = []
    for doc in export:
        if doc["decision_name"] in selective:
            continue  # exhaustive decisions only
        readings = []
        for pd in doc["potential_deutungen"]:
            rid = pd["id"]
            readings.append({
                "id": rid, "start": pd["start"], "end": pd["end"], "satz_id": pd.get("satz_id"),
                "abstrakt": pd.get("abstrakt"),
                "abstrakt_reasoning": pd.get("abstrakt_reasoning", ""),
                "selbst_aufgestellt": pd.get("selbst_aufgestellt"),
                "selbst_aufgestellt_reasoning": pd.get("selbst_aufgestellt_reasoning", ""),
                # corrected list (structural export blobs multi-provision values)
                "konkretes_gesetz": norms.get(rid, []),
                "bestimmt": tristate(bestimmt.get(rid)),
                "konkrete_bezugnahme_reasoning": pd.get("konkrete_bezugnahme_reasoning", ""),
                "vermutlich_keine_behauptung": bool(keine.get(rid, False)),
                "deutung": pd.get("deutung"),
                "deutung_reasoning": pd.get("deutung_reasoning", ""),
            })
        arguments = [{
            "id": pa["id"], "start": pa["start"], "end": pa["end"], "satz_id": pa.get("satz_id"),
            "deutung_id": pa.get("deutung_id"),
            "general_argument": pa.get("general_argument"),
            "wortlaut": pa.get("wortlaut"), "systematik": pa.get("systematik"),
            "geschichte": pa.get("geschichte"), "zweck": pa.get("zweck"),
            "annotation_method": pa.get("annotation_method"),
        } for pa in doc["potential_arguments"]]
        records.append({
            "decision_name": doc["decision_name"],
            "plain_text": doc["plain_text"],
            "document_structure": doc["document_structure"],
            "readings": readings,
            "arguments": arguments,
        })

    dst = out / "decisions"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "decisions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_read = sum(len(r["readings"]) for r in records)
    n_arg = sum(len(r["arguments"]) for r in records)
    print("\n--- decision-level (one record per exhaustively annotated decision) ---")
    print(f"  {len(records)} decisions, {n_read} reading annotations, "
          f"{n_arg} argument annotations -> {dst}/decisions.jsonl")
    return len(records)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dataset_release")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="skip running the builders; validate/assemble current data/")
    ap.add_argument("--skip-verify", action="store_true",
                    help="skip the `git diff` reproduction check")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    if not args.no_rebuild:
        run_builders(args.python)
        if not args.skip_verify and not verify_reproduces_release():
            sys.exit("Aborting: regenerated data does not match the committed release.")

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    print("\n=== assembling release ===")
    inst = assemble_instances(out)
    n_dec = build_decisions(out)
    (out / "MANIFEST.json").write_text(json.dumps({
        "instance_level": {"format": "list of {id, row, observed}", "datasets": inst},
        "decision_level": {"format": "JSONL, one exhaustive decision per line",
                           "n_decisions": n_dec},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRelease tree written to {out}/")


if __name__ == "__main__":
    main()
