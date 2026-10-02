from pydantic import BaseModel
from typing import Optional, List


class ScoreResponse(BaseModel):
    filepath: str
    anomaly_score: float
    classified_type: str          # transit / flare / eclipse / multi_flare / unknown
    confidence: float
    recon_error: float
    rank_estimate: Optional[int]


class AnomalyResult(BaseModel):
    rank: int
    filepath: str
    anomaly_score: float
    classified_type: Optional[str]
    confidence: Optional[float]
    is_planet_candidate: Optional[bool]
    best_period_days: Optional[float]


class EmbeddingPoint(BaseModel):
    filepath: str
    x: float
    y: float
    anomaly_score: float
    is_planet: bool
    classified_type: Optional[str]


class ActiveLearningFeedback(BaseModel):
    filepath: str
    feedback: str                 # "interesting" | "not_interesting" | "skip"
    classified_type: Optional[str]


class ReRankResponse(BaseModel):
    message: str
    new_top_5: List[AnomalyResult]