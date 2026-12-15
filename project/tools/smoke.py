"""Проверка работающего Compose, включая реальное оповещение о сдвиге."""
import argparse
import json
import os
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def read(url, value=None, headers=None):
    if value is not None:
        headers = {"Content-Type": "application/json"} | (headers or {})
    req = Request(url, data=json.dumps(value).encode() if value is not None else None, headers=headers or {})
    with urlopen(req, timeout=30) as resp:
        return json.load(resp)


def wait(check, timeout, label):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            if check():
                print(label, flush=True)
                return
        except (URLError, TimeoutError, ValueError, KeyError) as error:
            last = error
        time.sleep(2)
    raise RuntimeError(f"{label}: timeout ({last})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drift", action="store_true", help="сгенерировать сдвиг и дождаться webhook")
    args = parser.parse_args()
    api = "http://127.0.0.1:8080"
    prom = "http://127.0.0.1:9090"
    grafana = "http://127.0.0.1:3000"
    alertmanager = "http://127.0.0.1:9093"
    wait(lambda: read(f"{api}/health/ready")["status"] == "ready", 300, "Versioned Triton model is ready")

    import base64

    password = os.getenv("GRAFANA_ADMIN_PASSWORD", "youarebot-local")
    auth = base64.b64encode(f"admin:{password}".encode()).decode()
    headers = {"Authorization": f"Basic {auth}"}
    wait(lambda: read(f"{grafana}/api/dashboards/uid/you-are-bot", headers=headers)["dashboard"]["panels"],
         120, "Grafana dashboard provisioned")

    body = {"messages": [{"participant_index": 0, "text": f"Привет {time.time_ns()}"},
                         {"participant_index": 1, "text": "Здравствуйте!"}]}
    first = read(f"{api}/v1/predict", body)
    second = read(f"{api}/v1/predict", body)
    assert first["cache"] == "miss" and second["cache"] == "hit", (first, second)
    assert first["probabilities"] == second["probabilities"]
    assert len(first["probabilities"]) == 2 and all(0 <= p <= 1 for p in first["probabilities"])
    print("Requested model through API, cache miss → hit")

    def targets_ok():
        return {t["labels"]["job"] for t in read(f"{prom}/api/v1/targets")["data"]["activeTargets"]
                if t["health"] == "up"} >= {"api", "triton", "drift"}

    wait(targets_ok, 120, "Prometheus scrapes API, Triton and drift")
    query = urlencode({"query": 'up{job="triton"} == 1'})
    via_grafana = f"{grafana}/api/datasources/proxy/uid/youarebot-prom/api/v1/query?{query}"
    wait(lambda: read(via_grafana, headers=headers)["data"]["result"], 90,
         "Grafana reads live data from Prometheus")

    if args.drift:
        def metric(query):
            params = urlencode({"query": query})
            return read(f"{prom}/api/v1/query?{params}")["data"]["result"]

        last_cycle = "bot_drift_last_success_timestamp_seconds"
        wait(lambda: metric(f"{last_cycle} > 0"), 60, "Initial scheduled drift cycle completed")
        initial = float(metric(last_cycle)[0]["value"][1])
        payload = {"messages": [{"participant_index": i % 2, "text": "LATIN " * 90} for i in range(20)]}
        for _ in range(70):
            read(f"{api}/v1/predict", payload)
        wait(lambda: metric(f"{last_cycle} > {initial:.6f}"), 90, "A subsequent scheduled drift cycle completed")
        wait(lambda: metric("bot_drift_psi > 0.25"), 90, "Shifted traffic pushed PSI above 0.25")
        wait(lambda: any(a["labels"].get("alertname") == "DataDrift"
                         for a in read(f"{alertmanager}/api/v2/alerts")), 160, "DataDrift delivered to Alertmanager")
        wait(lambda: metric("bot_alert_notifications_total > 0"), 60,
             "Alertmanager delivered a webhook notification")


if __name__ == "__main__":
    main()
