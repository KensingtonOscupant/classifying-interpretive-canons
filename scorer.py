import weave
from weave import Scorer
from typing import List, Dict, Any
from dotenv import load_dotenv
import os
from pydantic import BaseModel, Field
import instructor
from instructor import Mode
from litellm import completion
from utilities import bootstrap_metric_cis, get_prompt, prompt_text


def _binary_pr_f1(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    tp = sum(1 for r in rows if r["y_pred"] == 1 and r["y_true"] == 1)
    fp = sum(1 for r in rows if r["y_pred"] == 1 and r["y_true"] == 0)
    fn = sum(1 for r in rows if r["y_pred"] == 0 and r["y_true"] == 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def _judge_pr_f1(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    tp = sum(int(r.get("tp", 0)) for r in rows)
    fp = sum(int(r.get("fp", 0)) for r in rows)
    fn = sum(int(r.get("fn", 0)) for r in rows)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    macro_f1 = sum(float(r.get("f1", 0.0)) for r in rows) / len(rows) if rows else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "macro_f1": macro_f1}


def _mode_for(model_name: str) -> Mode:
    # deepseek-v4-pro rejects forced tool_choice
    if "deepseek-v4-pro" in (model_name or ""):
        return Mode.JSON
    return Mode.TOOLS

load_dotenv()

class BinaryScorer(Scorer):

    @weave.op()
    def score(
        self,
        output: dict | None,
        observed: dict
        ) -> Any:

        y_pred = output.get("answer")
        category = output.get("category")
        y_true = observed[category]

        return {
            "y_pred": y_pred,
            "y_true": y_true,
            "correct": y_pred == observed[category]
        }
        
    @weave.op()
    def summarize(self, score_rows: list) -> dict | None:
        if not score_rows:
            return None
        
        n = len(score_rows)
        tp = sum(1 for r in score_rows if r["y_pred"] == 1 and r["y_true"] == 1)
        fp = sum(1 for r in score_rows if r["y_pred"] == 1 and r["y_true"] == 0)
        fn = sum(1 for r in score_rows if r["y_pred"] == 0 and r["y_true"] == 1)
        tn = sum(1 for r in score_rows if r["y_pred"] == 0 and r["y_true"] == 0)

        accuracy = (tp + tn) / (tp + tn + fp + fn) if n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        cis = bootstrap_metric_cis(score_rows, _binary_pr_f1)

        return {
            "n": n,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "accuracy": accuracy,
            "micro_recall": recall,
            "micro_precision": precision,
            "micro_f1": f1,
            "precision_ci": cis["precision"],
            "recall_ci": cis["recall"],
            "f1_ci": cis["f1"],
        }

class JudgeIndexResponse(BaseModel):
    """
    The judge maps a single predicted string to ONE gold index in the label list,
    or returns -1 if there is no valid match.
    """
    gold_index: int = Field(
        ...,
        description="Index in the gold label list this prediction matches, or -1 if invalid/no match."
    )

class BinaryJudgeScorer(Scorer):

    @weave.op()
    def score(
        self,
        output: Dict[str, Any] | None,
        observed: List[str]
    ):
        """
        Law-level counting with per-document gold-index matching.
        - Predictions are deduped.
        - Each prediction is judged to {gold_index ∈ [0..len(gold)-1]} or -1 (invalid).
        - TP: number of unique gold indices claimed once.
        - FP: invalid predictions OR reusing/taking a non-existent/already-used index.
        - FN: gold items not matched by any accepted index.
        """
        judge_model = os.getenv("JUDGE_LLM")
        client = instructor.from_litellm(completion, mode=_mode_for(judge_model))

        judge_system_prompt = get_prompt("judge_system_prompt")
        judge_prompt = get_prompt("judge_prompt")

        predictions = []
        category = None
        correct = False
        if output and isinstance(output, dict):
            predictions = output.get("answer", []) or []
            category = output.get("category")

        # dedupe while preserving order
        seen = set()
        preds = []
        for p in predictions:
            if p not in seen:
                seen.add(p)
                preds.append(p)

        # get actual gold items from the category key if available
        target = observed
        if category and isinstance(observed, dict) and category in observed:
            target = observed[category]

        # ensure gold is a list (avoid str being treated as iterable of chars)
        if isinstance(target, (list, tuple)):
            gold = list(target)
        elif not target:
            gold = []
        else:
            gold = [target]

        tp = fp = fn = 0
        used_indices = set()   # indices of gold that were correctly matched

        if not preds:
            # model said "no law" -> as many FN get added as there were gold items
            # since all gold items were missed (only applies if there were any gold items; else 0 FN)
            fn = len(gold)
            correct = len(gold) == 0
            # nothing-to-find correctly returned nothing is a perfect prediction
            f1 = 1.0 if len(gold) == 0 else 0.0
        else:
            for prediction in preds:
                jr = client.chat.completions.create(
                    model=judge_model,
                    response_model=JudgeIndexResponse,
                    max_retries=2,
                    messages=[
                        {"role": "system", "content": prompt_text(judge_system_prompt)},
                        {"role": "user", "content": prompt_text(judge_prompt).format(
                            correct=gold,  # pass the gold list so judge can choose an index
                            prediction=prediction
                        )}
                    ],
                )

                idx = jr.gold_index
                if 0 <= idx < len(gold) and idx not in used_indices:
                    used_indices.add(idx)
                else:
                    # invalid (-1), out-of-range, or duplicate index → count as FP
                    fp += 1

            tp = len(used_indices)
            fn = len(gold) - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            correct = tp == len(gold) and fp == 0 and fn == 0

        # stash accepted indices for downstream exact-match checks
        return {
            "pred": output or {},
            "norm_labels": gold,
            "accepted_indices": sorted(used_indices),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": f1,
            "correct": correct,
        }

    @weave.op()
    def summarize(self, score_rows: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        if not score_rows:
            return None

        n = len(score_rows)
        tp = sum(int(r.get("tp", 0)) for r in score_rows)
        fp = sum(int(r.get("fp", 0)) for r in score_rows)
        fn = sum(int(r.get("fn", 0)) for r in score_rows)

        # per-doc F1 (a.k.a. macro over documents). Use the per-row f1 set in
        # score() so the empty-gold / empty-pred case is credited as 1.0 instead
        # of being silently recomputed back to 0.0 from (tp=fp=fn=0).
        f1_scores = [float(row.get("f1", 0.0)) for row in score_rows]
        macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                           if (precision + recall) > 0 else 0.0)

        # exact match (per document): predicted exactly the full gold set and no extras
        exact_matches = 0
        for row in score_rows:
            gold = row.get("norm_labels", []) or []
            used = set(row.get("accepted_indices", []) or [])
            row_fp = int(row.get("fp", 0))
            is_em = (used == set(range(len(gold)))) and (row_fp == 0)
            exact_matches += int(is_em)

        exact_match = exact_matches / n if n > 0 else 0.0

        # define accuracy as exact-match rate for clarity
        accuracy = exact_match

        cis = bootstrap_metric_cis(score_rows, _judge_pr_f1)

        return {
            "n": n,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "macro_f1": macro_f1,       # macro over documents
            "exact_match": exact_match,
            "accuracy": accuracy,
            "precision_ci": cis["precision"],
            "recall_ci": cis["recall"],
            "f1_ci": cis["f1"],
            "macro_f1_ci": cis["macro_f1"],
        }
