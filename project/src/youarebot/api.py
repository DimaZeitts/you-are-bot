"""HTTP-скоринг диалога через Triton с кешем Redis."""
import hashlib
import json
import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, field_validator
from redis import Redis
from redis.exceptions import RedisError

from .serving_features import online_features

LOG = logging.getLogger(__name__)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(max_length=4000)]
    participant_index: Annotated[StrictInt, Field(ge=0, le=1)]


class Dialogue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: Annotated[list[Message], Field(min_length=1, max_length=128)]
    rel_pos: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.5

    @field_validator("messages")
    @classmethod
    def limit_text(cls, messages):
        if sum(len(m.text) for m in messages) > 16000:
            raise ValueError("dialogue exceeds 16000 characters")
        return messages


class Prediction(BaseModel):
    probabilities: tuple[float, float]
    model_version: str
    mode: Literal["demo", "competition"]
    cache: Literal["hit", "miss", "unavailable"]


def valid_probabilities(values):
    if not isinstance(values, list) or len(values) != 2 or not all(
        isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in values
    ):
        raise ValueError("expected two valid probabilities from the model")
    return values


def create_app(artifact_dir=None, triton_client=None, redis_client=None):
    registry = CollectorRegistry()
    requests = Counter("bot_predictions", "Requests reaching prediction handler", ["status"], registry=registry)
    for status in ("200", "500", "503"):
        requests.labels(status)
    latency = Histogram("bot_prediction_seconds", "Prediction handler latency", registry=registry,
                        buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
    cache = Counter("bot_cache", "Redis cache lookup results", ["result"], registry=registry)
    for result in ("hit", "miss", "unavailable"):
        cache.labels(result)
    redis_errors = Counter("bot_redis_errors", "Redis operation errors", ["operation"], registry=registry)

    @asynccontextmanager
    async def lifespan(app):
        release = Path(artifact_dir or os.environ.get("RELEASE_PATH", "/release"))
        meta = json.loads((release / "manifest.json").read_text())
        bundle = joblib.load(release / "features.joblib")
        http = triton_client or httpx.Client(base_url=os.getenv("TRITON_URL", "http://triton:8000"), timeout=30, trust_env=False)
        store = redis_client or Redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"),
                                              socket_timeout=1, socket_connect_timeout=1, decode_responses=True)
        app.state.release = meta
        app.state.bundle = bundle
        app.state.http = http
        app.state.redis = store
        app.state.route = f"/v2/models/youarebot/versions/{meta['version']}"
        try:
            yield
        finally:
            if triton_client is None:
                http.close()
            if redis_client is None:
                store.close()

    app = FastAPI(title="You Are Bot", lifespan=lifespan)

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready():
        try:
            app.state.http.get(app.state.route + "/ready", timeout=2).raise_for_status()
        except httpx.HTTPError as error:
            raise HTTPException(503, "model unavailable") from error
        return {"status": "ready", "version": app.state.release["version"], "mode": app.state.release["mode"]}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/predict", response_model=Prediction)
    def predict(dialogue: Dialogue):
        with latency.time():
            try:
                result = score(dialogue)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                requests.labels("503").inc()
                LOG.warning("Prediction unavailable: %s", type(error).__name__)
                raise HTTPException(503, "prediction unavailable") from error
            except Exception:
                requests.labels("500").inc()
                raise
            requests.labels("200").inc()
            return result

    def score(dialogue):
        meta, store = app.state.release, app.state.redis
        version = meta["version"]
        digest = hashlib.sha256(dialogue.model_dump_json().encode()).hexdigest()
        key = f"bot:cache:{version}:{digest}"
        lookup = "miss"
        try:
            value = store.get(key)
            cached = json.loads(value) if value else None
        except RedisError:
            redis_errors.labels("get").inc()
            lookup, cached = "unavailable", None
        except ValueError:
            redis_errors.labels("decode").inc()
            cached = None

        if cached is not None:
            try:
                probabilities = valid_probabilities(cached["p"])
                observed = cached["features"]
                lookup = "hit"
            except (ValueError, KeyError, TypeError):
                redis_errors.labels("decode").inc()
                cached = None
        cache.labels(lookup).inc()

        if cached is None:
            bundle = app.state.bundle
            messages = [m.model_dump() for m in dialogue.messages]
            features, observed = online_features(messages, dialogue.rel_pos, bundle["state"], bundle["config"])
            if not all(math.isfinite(x) or math.isnan(x) for x in features.flat):
                raise ValueError("infinite model feature")
            # При отсутствующей роли kNN-признаки заполняются NaN. Triton JSON
            # поддерживает только конечные числа, поэтому передаём FP64 бинарно.
            header = json.dumps({"inputs": [{"name": "features", "shape": list(features.shape),
                                              "datatype": "FP64", "parameters": {"binary_data_size": features.nbytes}}],
                                 "outputs": [{"name": "probabilities", "parameters": {"binary_data": False}}]}).encode()
            reply = app.state.http.post(app.state.route + "/infer",
                                       content=header + features.astype("<f8", copy=False).tobytes(),
                                       headers={"Inference-Header-Content-Length": str(len(header)),
                                                "Content-Type": "application/octet-stream"})
            reply.raise_for_status()
            output = reply.json()["outputs"][0]
            if output["name"] != "probabilities":
                raise ValueError("unexpected Triton output")
            probabilities = valid_probabilities(output["data"])
            try:
                store.setex(key, 300, json.dumps({"p": probabilities, "features": observed}, allow_nan=False))
            except RedisError:
                redis_errors.labels("set").inc()

        try:
            # В поток попадают и cache hit. Храним только числовые признаки.
            store.xadd(f"bot:observations:{version}", {"x": json.dumps(observed, allow_nan=False)},
                       maxlen=10000, approximate=True)
        except RedisError:
            redis_errors.labels("xadd").inc()
        return Prediction(probabilities=probabilities, model_version=version, mode=meta["mode"], cache=lookup)

    return app


app = create_app()
