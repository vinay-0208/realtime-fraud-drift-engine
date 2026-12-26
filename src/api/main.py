"""FastAPI real-time fraud scoring & TreeSHAP compliance service.

Endpoints:
  - POST /score   : Synchronous <50ms p99 fraud scoring + top-3 TreeSHAP reason codes
  - GET  /health  : Readiness check for model artifacts, Redis, and PostgreSQL
  - GET  /metrics : Prometheus exposition metrics
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, ORJSONResponse

from src.api.audit import AuditLogger, PostgresAuditLogger
from src.api.metrics import SCORE_REQUESTS_TOTAL, init_metrics, render_prometheus_metrics
from src.api.schemas import HealthResponse, ScoreRequest, ScoreResponse
from src.api.service import FraudScoringService
from src.config import Settings, get_settings
from src.features.online import RedisFeatureStore

logger = logging.getLogger(__name__)

HEALTH_PING_TIMEOUT_SEC: float = 1.0


async def _bounded_ping(
    ping_fn: Callable[[], bool],
    timeout: float = HEALTH_PING_TIMEOUT_SEC,
) -> bool:
    """Execute a synchronous dependency ping off the event loop with a hard timeout."""
    try:
        return bool(await asyncio.wait_for(asyncio.to_thread(ping_fn), timeout=timeout))
    except TimeoutError:
        return False
    except Exception:
        logger.warning("Dependency health ping failed unexpectedly.", exc_info=True)
        return False


def create_app(
    settings: Settings | None = None,
    feature_store: RedisFeatureStore | None = None,
    audit_logger: AuditLogger | None = None,
    scoring_service: FraudScoringService | None = None,
    artifacts_dir: str | Path | None = None,
) -> FastAPI:
    """Create configured FastAPI application with pre-loaded artifacts in lifespan."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_metrics()
        active_audit: AuditLogger = audit_logger or PostgresAuditLogger.from_settings(
            active_settings
        )
        active_audit.open()
        app.state.audit_logger = active_audit
        app.state.settings = active_settings

        if scoring_service is not None:
            app.state.scoring_service = scoring_service
        else:
            try:
                app.state.scoring_service = FraudScoringService.from_artifacts(
                    settings=active_settings,
                    feature_store=feature_store,
                    artifacts_dir=artifacts_dir,
                )
            except FileNotFoundError as exc:
                logger.error("Fraud model artifacts unavailable at startup: %s", exc)
                app.state.scoring_service = None

        try:
            yield
        finally:
            svc: FraudScoringService | None = getattr(app.state, "scoring_service", None)
            if svc is not None and feature_store is None:
                svc.feature_store.close()
            active_audit.close()

    app = FastAPI(
        title="Real-Time Fraud Detection & Drift Monitoring Engine",
        version="1.0.0",
        default_response_class=ORJSONResponse,
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        if request.url.path == "/score":
            SCORE_REQUESTS_TOTAL.labels(status="422").inc()
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": jsonable_encoder(exc.errors())},
        )

    @app.post("/score", response_model=ScoreResponse, status_code=status.HTTP_200_OK)
    def score_transaction(
        payload: ScoreRequest,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> ScoreResponse:
        svc: FraudScoringService | None = getattr(request.app.state, "scoring_service", None)
        if svc is None:
            SCORE_REQUESTS_TOTAL.labels(status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Scoring model artifacts are not loaded. Run training pipeline first.",
            )

        try:
            response, audit_record = svc.score_transaction(payload)
        except Exception as exc:
            SCORE_REQUESTS_TOTAL.labels(status="500").inc()
            logger.exception("Unhandled inference error for transaction_id=%s", payload.transaction_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal scoring error.",
            ) from exc

        audit_sink: AuditLogger | None = getattr(request.app.state, "audit_logger", None)
        if audit_sink is not None:
            background_tasks.add_task(audit_sink.write_audit_log, audit_record)

        return response

    @app.get("/health", response_model=HealthResponse)
    async def health_check(request: Request, response: Response) -> HealthResponse:
        svc: FraudScoringService | None = getattr(request.app.state, "scoring_service", None)
        audit_sink: AuditLogger | None = getattr(request.app.state, "audit_logger", None)

        model_loaded = svc is not None
        redis_check = (
            _bounded_ping(svc.feature_store.ping, timeout=HEALTH_PING_TIMEOUT_SEC)
            if svc is not None
            else asyncio.sleep(0, result=False)
        )
        postgres_check = (
            _bounded_ping(audit_sink.ping, timeout=HEALTH_PING_TIMEOUT_SEC)
            if audit_sink is not None
            else asyncio.sleep(0, result=False)
        )
        redis_ok, postgres_ok = await asyncio.gather(redis_check, postgres_check)

        if not model_loaded:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            overall = "unhealthy"
        elif redis_ok and postgres_ok:
            overall = "healthy"
        else:
            # Scoring still serves HTTP 200 via Redis cold-start fallback & non-blocking audit
            overall = "degraded"

        thresholds_dict = (
            {
                "tau_challenge": svc.thresholds.tau_challenge,
                "tau_block": svc.thresholds.tau_block,
            }
            if svc is not None
            else None
        )
        return HealthResponse(
            status=overall,
            model_loaded=model_loaded,
            model_version=svc.model_version if svc is not None else None,
            redis_ok=redis_ok,
            postgres_ok=postgres_ok,
            thresholds=thresholds_dict,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        body, content_type = render_prometheus_metrics()
        return Response(content=body, media_type=content_type)

    return app


app = create_app()
