"""FastAPI real-time fraud scoring and compliance explainability service."""

from src.api.audit import AuditLogger, InMemoryAuditLogger, PostgresAuditLogger
from src.api.explainer import TreeShapReasonExtractor
from src.api.main import app, create_app
from src.api.schemas import HealthResponse, ReasonCode, ScoreRequest, ScoreResponse
from src.api.service import FraudScoringService, RedisCircuitBreaker

__all__ = [
    "AuditLogger",
    "FraudScoringService",
    "HealthResponse",
    "InMemoryAuditLogger",
    "PostgresAuditLogger",
    "ReasonCode",
    "RedisCircuitBreaker",
    "ScoreRequest",
    "ScoreResponse",
    "TreeShapReasonExtractor",
    "app",
    "create_app",
]
