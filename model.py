import weave
import instructor
from instructor import Mode
from litellm import completion
from pydantic import BaseModel, create_model
from weave import Model
from dotenv import load_dotenv
from config import Config
from enums import Category, CategoryType

load_dotenv()

"""these are only here because of a deserialization issue in Weave, see below"""
system_prompt = None
user_prompt = None

def set_prompts(
    system: weave.trace.refs.ObjectRef,
    user: weave.trace.refs.ObjectRef,
) -> None:
    global system_prompt, user_prompt
    system_prompt = system
    user_prompt = user

def _mode_for(model_name: str) -> Mode:
    # deepseek-v4 reasoning models reject forced tool_choice
    if "deepseek-v4" in model_name:
        return Mode.JSON
    # minimax-m3 emits parallel tool calls under Mode.TOOLS, breaking instructor
    if "minimax" in model_name:
        return Mode.JSON
    return Mode.TOOLS  # default for openai, anthropic etc


def _request_kwargs_for(model_name: str) -> dict:
    if "minimax" in model_name:
        # Pin OpenRouter routing to MiniMax's own endpoint (no reseller fallback)
        # and force JSON output; instructor's litellm patch does not forward
        # response_format on its own. Mode.JSON alone still yields row failures.
        return {
            "max_retries": 6,
            "response_format": {"type": "json_object"},
            "extra_body": {"provider": {"only": ["minimax"], "allow_fallbacks": False}},
        }
    return {"max_retries": 6}

def _field_name_for(category: Category) -> str:
    if category is Category.ARGUMENT:
        return "argument_present"
    if category.category_type is CategoryType.ARGUMENTS:
        return f"{category.value}_argument_present"
    return category.value

def _build_response_model(category: Category) -> type[BaseModel]:
    field_name = _field_name_for(category)
    answer_type = list[str] if category == Category.KONKRETES_GESETZ else bool
    return create_model(
        "Output",
        reasoning=(str, ...),
        **{field_name: (answer_type, ...)},
    )

class Classifier(Model):
    """Keeping these here only because it enables automatic prompt versioning in Weave.
    Due to a deserialization issue, it is not possible to reference these class attributes
    further down, which is why I am falling back to using synonymous global variables."""
    system_prompt: weave.trace.refs.ObjectRef
    user_prompt: weave.trace.refs.ObjectRef
    cfg: Config

    @weave.op()
    def predict(self, row: dict):
        # best practice to instantiate client here
        client = instructor.from_litellm(completion, mode=_mode_for(self.cfg.llm_name))
        
        if system_prompt is None or user_prompt is None:
            raise RuntimeError("Prompts not initialized. Call set_prompts before predict().")

        response_model = _build_response_model(self.cfg.category)

        parsed = client.chat.completions.create(
            model=self.cfg.llm_name,
            response_model=response_model,
            messages=[
                {"role": "system", "content": system_prompt.get().content},
                {"role": "user", "content": user_prompt.get().content.format(**row)},
            ],
            **_request_kwargs_for(self.cfg.llm_name),
        )

        answer = getattr(parsed, _field_name_for(self.cfg.category))

        return {
            'reasoning': parsed.reasoning,
            'answer': answer,
            'category': self.cfg.category,
        }