"""Периодический расчёт PSI по скользящему окну запросов и webhook для алертов."""
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest
from redis import Redis

from .serving_features import DRIFT_FEATURES

LOG = logging.getLogger("uvicorn.error")


def population_stability(reference, values):
    n = len(reference["counts"])
    observed = np.bincount(np.searchsorted(reference["cuts"], values, side="left"), minlength=n)
    expected = np.asarray(reference["counts"], dtype=float) + 0.5
    observed = observed + 0.5
    p, q = expected / expected.sum(), observed / observed.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def read_window(client, version, now, window):
    rows = client.xrevrange(f"bot:observations:{version}", max=f"{int(now * 1000)}-18446744073709551615",
                           min=f"{int((now - window) * 1000)}-0", count=10000)
    if not rows:
        return np.empty((0, len(DRIFT_FEATURES)))
    return np.asarray([json.loads(payload["x"]) for _, payload in rows], dtype=float).reshape(-1, len(DRIFT_FEATURES))


def create_app(release_path=None, redis_client=None):
    registry = CollectorRegistry()
    psi = Gauge("bot_drift_psi", "Population Stability Index", ["feature"], registry=registry)
    count = Gauge("bot_drift_window_samples", "Participant rows in the current window", registry=registry)
    ready = Gauge("bot_drift_window_ready", "1 when enough observations exist", registry=registry)
    last = Gauge("bot_drift_last_success_timestamp_seconds", "Last successful drift job", registry=registry)
    notifications = Counter("bot_alert_notifications", "Alerts received from Alertmanager", registry=registry)
    errors = Gauge("bot_drift_job_error", "1 when last drift job failed", registry=registry)

    def evaluate(store, version, profile, window, minimum):
        now = time.time()
        rows = read_window(store, version, now, window)
        count.set(len(rows))
        ready.set(int(len(rows) >= minimum))
        for i, name in enumerate(DRIFT_FEATURES):
            value = population_stability(profile[name], rows[:, i]) if len(rows) >= minimum else float("nan")
            psi.labels(name).set(value)
        last.set(now)
        errors.set(0)

    @asynccontextmanager
    async def lifespan(app):
        release = Path(release_path or os.getenv("RELEASE_PATH", "/release"))
        version = json.loads((release / "manifest.json").read_text())["version"]
        profile = json.loads((release / "reference.json").read_text())
        interval = int(os.getenv("DRIFT_INTERVAL_SECONDS", "30"))
        window = int(os.getenv("DRIFT_WINDOW_SECONDS", "86400"))
        minimum = int(os.getenv("DRIFT_MIN_SAMPLES", "100"))
        if min(interval, window, minimum) <= 0:
            raise ValueError("drift interval, window and minimum must be positive")
        store = redis_client or Redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"),
                                              socket_timeout=2, socket_connect_timeout=2, decode_responses=True)

        async def run():
            while True:
                try:
                    await asyncio.to_thread(evaluate, store, version, profile, window, minimum)
                except Exception:
                    errors.set(1)
                    LOG.exception("Drift job failed")
                await asyncio.sleep(interval)

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if redis_client is None:
                store.close()

    app = FastAPI(title="You Are Bot ML monitor", lifespan=lifespan)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/alerts")
    def alert(payload: dict):
        alerts = [{"name": a.get("labels", {}).get("alertname"), "status": a.get("status"),
                   "feature": a.get("labels", {}).get("feature")} for a in payload.get("alerts", [])]
        notifications.inc(len(alerts))
        LOG.warning("alert_notification %s", json.dumps(alerts, ensure_ascii=False))
        return {"received": len(alerts)}

    return app


app = create_app()
