"""CountBenchQA evaluation with the VLMEvalKit numeric matching rule."""

import json
from pathlib import Path
from typing import Any

from mindspeed_mm.fsdp.log import print_rank

from .impl_base import BaseEvaluator


class CountBenchQAEvaluator(BaseEvaluator):
    """Use the same answer substring scoring rule as VLMEvalKit."""

    def __init__(self, result_output_path: str, model_name: str, dataset_name: str):
        self.result_output_path = Path(result_output_path)
        self.result_prefix = f"{model_name}_{dataset_name}"
        self.predictions: list[dict[str, Any]] = []
        self.scores: list[float] = []

    def update(self, item: dict[str, Any], prediction: str) -> None:
        prediction = str(prediction).strip()
        answer = str(item["answer"]).strip()
        score = float(answer in prediction)
        self.predictions.append(
            {"index": str(item["index"]), "prediction": prediction, "answer": answer, "score": score}
        )
        self.scores.append(score)

    def finalize(self) -> dict[str, Any]:
        metrics = {
            "dataset": "countbenchqa",
            "metric": "accuracy",
            "overall": round(100.0 * sum(self.scores) / len(self.scores), 2) if self.scores else 0.0,
            "num_samples": len(self.scores),
        }
        self.result_output_path.mkdir(parents=True, exist_ok=True)
        predictions_path = self.result_output_path / f"{self.result_prefix}_predictions.json"
        metrics_path = self.result_output_path / f"{self.result_prefix}_metrics.json"
        with predictions_path.open("w", encoding="utf-8") as file:
            json.dump(self.predictions, file, ensure_ascii=False, indent=2)
        with metrics_path.open("w", encoding="utf-8") as file:
            json.dump(metrics, file, ensure_ascii=False, indent=2)
        print_rank(print, f"Predictions saved to: {predictions_path}")
        print_rank(print, f"Metrics saved to: {metrics_path}")
        return metrics
