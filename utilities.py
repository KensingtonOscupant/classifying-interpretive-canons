import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import weave
from weave.trace.context import weave_client_context


@lru_cache(maxsize=None)
def get_prompt(prompt_name: str, model_slug: str | None = None, prompt_setup: str | None = None):
    """Read a prompt from disk. If a Weave client is active, also publish a
    versioned StringPrompt and return its ref (so eval traces link to the
    prompt version). Otherwise return the raw text — lets the optimizer use
    the same scorer code without requiring weave.init().

    When both model_slug and prompt_setup are provided, the prompt is looked
    up under prompts/<model_slug>/<prompt_setup>/ and the Weave version series
    is namespaced as <model_slug>__<prompt_setup>__<prompt_name> so each combo
    has its own independent version history. Without those args (e.g. the
    judge prompts) the lookup stays at prompts/<prompt_name>.txt.
    """
    if model_slug and prompt_setup:
        prompt_path = Path("prompts") / model_slug / prompt_setup / f"{prompt_name}.txt"
        weave_name = f"{model_slug}__{prompt_setup}__{prompt_name}"
    else:
        prompt_path = Path("prompts") / f"{prompt_name}.txt"
        weave_name = prompt_name

    prompt_text = prompt_path.read_text()

    if weave_client_context.get_weave_client() is None:
        return prompt_text

    return weave.publish(weave.StringPrompt(prompt_text), name=weave_name)


def prompt_text(p) -> str:
    """Resolve a get_prompt() return value to plain text, whether it's a
    Weave ref or already a string."""
    return p.get().content if hasattr(p, "get") else p


def bootstrap_metric_cis(
    score_rows: List[Dict[str, Any]],
    metric_fn: Callable[[List[Dict[str, Any]]], Dict[str, float]],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Tuple[float, float]]:
    """Cluster-bootstrap CIs over score rows.

    metric_fn takes a list of rows and returns {metric_name: value}. One row =
    one example/document, so within-row correlations (e.g. multiple gold laws
    per document) are preserved by resampling whole rows.
    """
    if not score_rows:
        return {}

    rng = random.Random(seed)
    n = len(score_rows)
    samples: Dict[str, List[float]] = {k: [] for k in metric_fn(score_rows)}
    for _ in range(n_resamples):
        resampled = [score_rows[rng.randrange(n)] for _ in range(n)]
        for k, v in metric_fn(resampled).items():
            samples[k].append(v)

    out: Dict[str, Tuple[float, float]] = {}
    for k, vals in samples.items():
        vals.sort()
        lo = vals[int((alpha / 2) * n_resamples)]
        hi = vals[int((1 - alpha / 2) * n_resamples) - 1]
        out[k] = (lo, hi)
    return out
