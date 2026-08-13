#!/usr/bin/env bash
set -euo pipefail

MODELS=(
  "deepseek/deepseek-v4-pro"
  "deepseek/deepseek-v4-flash"
  "openrouter/google/gemini-3.5-flash-lite"
  "openrouter/minimax/minimax-m3"
)

CATEGORIES=(
  nicht_abstrakt
  konkretes_gesetz
  nicht_selbst_aufgestellt
  argument
  wortlaut
  systematik
  geschichte
  zweck
)

PROMPT_SETUPS=(
  expert_hand_crafted
  gepa_with_seed_prompt
  gepa_without_seed_prompt
)

SPLIT="test"

for model in "${MODELS[@]}"; do
  for category in "${CATEGORIES[@]}"; do
    for prompt_setup in "${PROMPT_SETUPS[@]}"; do
      echo ">>> $model | $category | $prompt_setup | $SPLIT"
      uv run python eval.py \
        --cfg.category "$category" \
        --cfg.split "$SPLIT" \
        --cfg.llm_name "$model" \
        --cfg.prompt_setup "$prompt_setup"
    done
  done
done
