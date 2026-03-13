import math
from dataclasses import dataclass
from typing import Dict, List

import torch


@dataclass
class CalibrationState:
    temperature: float
    sample_count: int


class LoopTemperatureCalibrator:
    def __init__(
        self,
        initial_temperature: float = 1.0,
        min_samples: int = 25,
        update_interval: int = 10,
        max_history: int = 2000,
    ) -> None:
        self.temperature = float(max(initial_temperature, 1e-3))
        self.min_samples = int(max(min_samples, 1))
        self.update_interval = int(max(update_interval, 1))
        self.max_history = int(max(max_history, 100))
        self.raw_scores: List[float] = []
        self.labels: List[int] = []

    @staticmethod
    def _clip_probability(score: float) -> float:
        return float(min(max(score, 1e-6), 1.0 - 1e-6))

    @classmethod
    def score_to_logit(cls, score: float) -> float:
        clipped = cls._clip_probability(score)
        return float(math.log(clipped / (1.0 - clipped)))

    @classmethod
    def logit_to_probability(cls, logit: float) -> float:
        return cls._clip_probability(1.0 / (1.0 + math.exp(-logit)))

    def predict_probability(self, raw_score: float) -> float:
        logit = self.score_to_logit(raw_score)
        scaled_logit = logit / max(self.temperature, 1e-6)
        return self.logit_to_probability(scaled_logit)

    def _fit_temperature(self) -> float:
        logits = torch.tensor(
            [self.score_to_logit(score) for score in self.raw_scores],
            dtype=torch.float32,
        )
        labels = torch.tensor(self.labels, dtype=torch.float32)
        log_temperature = torch.nn.Parameter(torch.log(torch.tensor(self.temperature, dtype=torch.float32)))
        optimizer = torch.optim.LBFGS(
            [log_temperature],
            lr=0.2,
            max_iter=60,
            tolerance_change=1e-9,
            tolerance_grad=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = torch.exp(log_temperature).clamp(1e-3, 100.0)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits / temperature, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        fitted = torch.exp(log_temperature).clamp(1e-3, 100.0).item()
        self.temperature = float(fitted)
        return self.temperature

    def add_observation(self, raw_score: float, label: int) -> float:
        if label not in (0, 1):
            return self.temperature
        self.raw_scores.append(float(raw_score))
        self.labels.append(int(label))
        if len(self.raw_scores) > self.max_history:
            overflow = len(self.raw_scores) - self.max_history
            self.raw_scores = self.raw_scores[overflow:]
            self.labels = self.labels[overflow:]
        should_fit = (
            len(self.raw_scores) >= self.min_samples
            and len(self.raw_scores) % self.update_interval == 0
        )
        if should_fit:
            self._fit_temperature()
        return self.temperature

    def get_state(self) -> CalibrationState:
        return CalibrationState(
            temperature=float(self.temperature),
            sample_count=len(self.raw_scores),
        )

    def state_dict(self) -> Dict[str, float]:
        state = self.get_state()
        return {
            "temperature": state.temperature,
            "sample_count": state.sample_count,
        }
