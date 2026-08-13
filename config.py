from dataclasses import dataclass
from typing import Optional
from enums import Category

@dataclass
class Config:
    project_name: str = "icml-2026-test-3" #TODO: later provide no default here and load project name via shell
    split: str = "test"
    category: Category = Category.GESCHICHTE
    llm_name: str = "deepseek/deepseek-v4-pro"
    prompt_setup: str = "gepa_with_seed_prompt"
    model_slug: Optional[str] = None
    leaderboard_name: Optional[str] = None
    description: Optional[str] = None
    temperature: float = 1.0
    system_prompt: str = ""
    user_prompt: str = ""

    # the following generates default names for system and user prompt but still allows overrides
    def __post_init__(self):
        category = self.category
        if isinstance(category, str):
            category = Category(category)

        prefix = f"{category.category_type.value}_{category.value.lower()}"

        if not self.system_prompt:
            self.system_prompt = f"{prefix}_system_prompt"

        if not self.user_prompt:
            self.user_prompt = f"{prefix}_user_prompt"

        # Derive a filesystem-safe model slug from llm_name, e.g.
        # "deepseek/deepseek-v4-pro" -> "deepseek_v4_pro". Override via
        # --cfg.model_slug when the auto-derived value doesn't match a dir
        # (e.g. --cfg.model_slug human_expert).
        if not self.model_slug:
            self.model_slug = self.llm_name.split("/")[-1].replace("-", "_")

        if not self.leaderboard_name:
            self.leaderboard_name = f"{self.llm_name}_using_{self.prompt_setup}"

    """re system_prompt and user_prompt: only the name of the prompt goes here! actual prompt gets
    fetched from wandb. Write your prompts into the /prompt dir. system works like this so we can
    use wandb prompt version control"""
