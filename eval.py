import weave
import os
from dotenv import load_dotenv
import asyncio
from utilities import get_prompt
from jsonargparse import ArgumentParser
from config import Config
from pdb import set_trace as st

def main():
    load_dotenv()
    project_name = os.getenv("PROJECT_NAME")

    parser = ArgumentParser()
    parser.add_class_arguments(Config, "cfg")
    args = parser.parse_args()
    cfg = parser.instantiate_classes(args).cfg
    
    weave.init(project_name)

    from model import Classifier, set_prompts

    # calling prompts here due to deserialization bug in weave, see more in model.py
    system_prompt    = get_prompt(cfg.system_prompt, cfg.model_slug, cfg.prompt_setup)
    user_prompt      = get_prompt(cfg.user_prompt,   cfg.model_slug, cfg.prompt_setup)
    set_prompts(system_prompt, user_prompt)

    model            = (
        Classifier(
            name=cfg.leaderboard_name,
            description=cfg.description,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            cfg=cfg,
        )
)

    evaluation = weave.ref(f"{cfg.category.lower()}_{cfg.split}_eval").get()

    asyncio.run(evaluation.evaluate(model))
    weave.finish()

if __name__ == "__main__":
    main()

"""i want to be able to do uv run main.py --cfg.model_config.model gpt-4.1
    --cfg.model_config.prompt_setup 'special preprocessing'
    --cfg.model_config.description 'this is some description'
    leaderboard name is by default created from model and prompt setup
    so i think i want a set of model config params (model name, temp)
    a set of wandb params (description, leaderboard_name, but the latter optional because generated)

    It is jist one experiment. And with setting the 'category' parameter, it pulls all the right
    prompts in, and that's it. Ah and then theres also the difference in what you pass to the model
    depending on whether deutung or argument (this is also derived from the category, I will just put some
    class somewhere that lists which ones are deutung and which ones are argument models. Kind of what i have
    right now with the enums).
    Maybe I can just do a **placeholders there. Sounds good.
"""