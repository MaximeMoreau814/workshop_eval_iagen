"""Step 3 - Métrique déterministe (Json correctness).
"""
from pydantic import BaseModel
from deepeval.metrics import JsonCorrectnessMetric
from eval.common.deepeval_model import build_deepeval_model


class ITActionPlan(BaseModel):
    ticket_id: str
    status: str
    next_step: str


def json_correctness_metric(threshold: float) -> JsonCorrectnessMetric:
    model = build_deepeval_model()
    return JsonCorrectnessMetric(
        model=model,
        expected_schema=ITActionPlan,
        threshold=threshold,
        strict_mode=True,
        async_mode=False,
    )