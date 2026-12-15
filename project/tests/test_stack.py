import json
import time

import httpx
import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError

from youarebot.api import create_app
from youarebot.data import build_submission
from youarebot.demo import example, train_demo
from youarebot.drift import create_app as create_monitor
from youarebot.drift import population_stability, read_window
from youarebot.serving_features import DRIFT_FEATURES, online_features


class MemoryRedis:
    def __init__(self):
        self.items = {}
        self.rows = []
        self.offline = False

    def get(self, key):
        if self.offline:
            raise ConnectionError
        return self.items.get(key)

    def setex(self, key, ttl, value):
        assert ttl == 300
        self.items[key] = value

    def xadd(self, key, payload, maxlen, approximate):
        if self.offline:
            raise ConnectionError
        assert maxlen == 10000 and approximate
        millis = int(time.time() * 1000)
        self.rows.append((f"{millis}-{len(self.rows)}", payload))

    def xrevrange(self, key, max, min, count):
        assert key.startswith("bot:observations:")
        lower, upper = int(min.split("-")[0]), int(max.split("-")[0])
        return [(i, p) for i, p in reversed(self.rows) if lower <= int(i.split("-")[0]) <= upper][:count]


@pytest.fixture(scope="session")
def release(tmp_path_factory):
    path = tmp_path_factory.mktemp("releases") / "demo"
    manifest = train_demo(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = path / "models" / "youarebot" / manifest["version"] / "model.onnx"
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return path, manifest, session


@pytest.fixture
def services(release):
    path, meta, session = release
    state = {"calls": 0, "offline": False}

    def infer(request):
        assert request.url.path.startswith(f"/v2/models/youarebot/versions/{meta['version']}/")
        if state["offline"]:
            return httpx.Response(503)
        if request.url.path.endswith("/ready"):
            return httpx.Response(200)
        assert request.url.path.endswith("/infer")
        state["calls"] += 1
        length = int(request.headers["Inference-Header-Content-Length"])
        header = json.loads(request.content[:length])
        assert header["inputs"][0]["datatype"] == "FP64"
        vector = np.frombuffer(request.content[length:], dtype="<f8").reshape(2, meta["features"])
        probs = session.run(None, {"features": vector})[0].tolist()
        return httpx.Response(200, json={"outputs": [{"name": "probabilities", "data": probs}]})

    redis = MemoryRedis()
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(infer)) as upstream:
        with TestClient(create_app(path, upstream, redis)) as client:
            yield client, state, redis


def test_export_parity_and_online_features(release):
    path, meta, session = release
    assert meta["max_abs_error"] < 1e-4
    assert meta["validation_rows"] == 48
    with pytest.raises(FileExistsError):
        train_demo(path)
    bundle = joblib.load(path / "features.joblib")
    messages, _ = example(120)
    inputs, observations = online_features(messages, 0.5 / 24, bundle["state"], bundle["config"])
    assert inputs.shape == (2, meta["features"])
    assert len(observations[0]) == len(DRIFT_FEATURES)
    p = session.run(None, {"features": inputs})[0]
    assert p.shape == (2,)
    assert np.all((0 <= p) & (p <= 1))


def test_cache_serving_and_validation(services):
    client, upstream, redis = services
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").json()["mode"] == "demo"
    body = {"messages": example(130)[0], "rel_pos": .35}
    first = client.post("/v1/predict", json=body)
    second = client.post("/v1/predict", json=body)
    assert first.status_code == second.status_code == 200
    assert first.json()["cache"] == "miss"
    assert second.json()["cache"] == "hit"
    assert first.json()["probabilities"] == second.json()["probabilities"]
    assert upstream["calls"] == 1
    assert len(redis.rows) == 2
    assert client.post("/v1/predict", json={"messages": []}).status_code == 422
    assert client.post("/v1/predict", json={"messages": [{"text": "", "participant_index": True}]}).status_code == 422
    assert client.post("/v1/predict", json=body | {"rel_pos": 2}).status_code == 422
    assert 'bot_cache_total{result="hit"} 1.0' in client.get("/metrics").text


def test_redis_degrades_and_partial_dialogue(services):
    client, upstream, redis = services
    redis.offline = True
    payload = {"messages": [{"participant_index": 0, "text": "Добрый день"}]}
    assert client.post("/v1/predict", json=payload).json()["cache"] == "unavailable"
    upstream["offline"] = True
    assert client.get("/health/ready").status_code == 503
    assert client.post("/v1/predict", json=payload).status_code == 503
    assert 'bot_predictions_total{status="503"} 1.0' in client.get("/metrics").text


def test_psi_and_time_window():
    reference = {"cuts": [0.5], "counts": [50, 50]}
    assert population_stability(reference, [0, 1] * 50) == pytest.approx(0)
    assert population_stability(reference, [1] * 100) > 0.25
    redis = MemoryRedis()
    payload = {"x": json.dumps([[5] * len(DRIFT_FEATURES)] * 2)}
    redis.rows = [("90000-0", payload), ("99000-0", payload), ("101000-0", payload)]
    assert read_window(redis, "v", 100, 5).shape == (2, len(DRIFT_FEATURES))
    assert read_window(redis, "v", 50, 5).shape == (0, len(DRIFT_FEATURES))


def test_periodic_drift_and_notification(release, monkeypatch, caplog):
    monkeypatch.setenv("DRIFT_MIN_SAMPLES", "4")
    monkeypatch.setenv("DRIFT_INTERVAL_SECONDS", "1")
    redis = MemoryRedis()
    path, meta, _ = release
    with TestClient(create_monitor(path, redis)) as client:
        for _ in range(2):
            redis.xadd(f"bot:observations:{meta['version']}", {"x": json.dumps([[1000] * len(DRIFT_FEATURES)] * 2)},
                       maxlen=10000, approximate=True)
        for _ in range(30):
            metrics = client.get("/metrics").text
            if "bot_drift_window_ready 1.0" in metrics:
                break
            time.sleep(.05)
        assert "bot_drift_window_ready 1.0" in metrics
        assert 'bot_drift_psi{feature="len_mean"}' in metrics
        assert client.post("/alerts", json={"alerts": [{"labels": {"alertname": "DataDrift"}, "status": "firing"}]}).json() == {
            "received": 1
        }
        assert "alert_notification" in caplog.text


def test_submission_uses_ytest_ids_in_template_order():
    test_rows = pd.DataFrame({"ID": ["001", "opaque-id"]})
    template = pd.DataFrame({"ID": ["opaque-id", "001"]})
    submission = build_submission(test_rows, [0.2, 0.7], template)
    assert submission.to_dict("records") == [
        {"ID": "opaque-id", "is_bot": 0.7}, {"ID": "001", "is_bot": 0.2},
    ]
    with pytest.raises(ValueError, match="диапазоне"):
        build_submission(test_rows, [0.2, np.inf], template)
    with pytest.raises(ValueError, match="уникальные"):
        build_submission(test_rows, [0.2, 0.7], pd.DataFrame({"ID": ["001", "001"]}))
