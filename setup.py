import json
import weave
from weave import Dataset, Evaluation
from weave.flow import leaderboard
from weave.trace.ref_util import get_ref
from dotenv import load_dotenv
import os
from scorer import BinaryScorer, BinaryJudgeScorer
from enums import Category, CategoryType, Split

load_dotenv()

project_name = os.getenv("PROJECT_NAME")

weave.init(project_name)

for class_type in CategoryType:
    for split in Split:
        for category in Category.by_type(class_type):

            category_slug = category.value.lower()

            file_path = f"data/{class_type}/{split}/{category_slug}_{split}_set.json"
            with open (file_path, encoding="utf-8") as f:
                rows = json.load(f)

            dataset_object = Dataset(rows=rows)
            dataset_ref = weave.publish(dataset_object, name=f"{category_slug}_{split}_set")

            scorer = BinaryScorer()

            if category is Category.KONKRETES_GESETZ:
                scorer = BinaryJudgeScorer()

            if split is Split.TEST:
                # create eval object for test
                evaluation = Evaluation(
                    dataset=dataset_ref,
                    scorers=[scorer],
                    trials=1,
                )

            else:
                # create eval objects for validation
                evaluation = Evaluation(
                    dataset=dataset_ref, 
                    scorers=[scorer],
                )

            weave.publish(evaluation, name=f"{category_slug}_{split.value}_eval")

            if category is Category.KONKRETES_GESETZ:
                # create leaderboard for respective split
                leaderboard_spec = leaderboard.Leaderboard(
                    columns=[
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="accuracy",
                            ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="precision"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="recall"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="f1"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="macro_f1"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryJudgeScorer",
                        summary_metric_path="exact_match"
                        )
                        ],
                )

                weave.publish(leaderboard_spec, f"{category_slug}_{split.value}_set_leaderboard")

            else: 
                # create leaderboard for respective split
                leaderboard_spec = leaderboard.Leaderboard(
                    columns=[
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryScorer",
                        summary_metric_path="accuracy",
                            ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryScorer",
                        summary_metric_path="micro_recall"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryScorer",
                        summary_metric_path="micro_precision"
                        ),
                        leaderboard.LeaderboardColumn(
                        evaluation_object_ref=get_ref(evaluation).uri(),
                        scorer_name="BinaryScorer",
                        summary_metric_path="micro_f1"
                        )
                        ],
                )

                weave.publish(leaderboard_spec, f"{category_slug}_{split.value}_set_leaderboard")

