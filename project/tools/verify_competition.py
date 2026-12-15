"""Сверка онлайн-прогнозов Triton с сабмитом того же релиза v5."""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def read(url, value=None):
    if value is None:
        request = Request(url)
    else:
        request = Request(url, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--test", type=Path, required=True, help="test.json из соревнования")
    parser.add_argument("--ytest", type=Path, required=True, help="ytest.csv из соревнования")
    parser.add_argument("--submission", type=Path, required=True, help="Сабмит проверяемого релиза")
    parser.add_argument("--report", type=Path, help="JSON-отчёт со сводными метриками")
    parser.add_argument("--limit", type=int, default=0, help="Число равномерно выбранных диалогов, 0 — все")
    args = parser.parse_args()
    base = args.api.rstrip("/")
    ready = read(f"{base}/health/ready")
    if ready.get("mode") != "competition":
        raise RuntimeError("API должен обслуживать соревновательный релиз")

    dialogues = list(json.loads(args.test.read_text()).items())
    if not dialogues or args.limit < 0:
        parser.error("Нужен непустой test.json и неотрицательный --limit")
    with args.ytest.open(newline="", encoding="utf-8-sig") as file:
        labels = list(csv.DictReader(file))
    ids = {(r["dialog_id"], int(r["participant_index"])): r["ID"] for r in labels}
    if (len(ids) != len(labels) or len(set(ids.values())) != len(ids) or "" in ids.values()
            or ids.keys() != {(key, p) for key, _ in dialogues for p in (0, 1)}):
        raise ValueError("В ytest.csv нужна уникальная пара (dialog_id, participant_index) и ID для каждой роли")
    with args.submission.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    expected = {r["ID"]: float(r["is_bot"]) for r in rows}
    if (len(expected) != len(rows) or expected.keys() != set(ids.values())
            or not all(math.isfinite(p) and 0 <= p <= 1 for p in expected.values())):
        raise ValueError("В сабмите нужны уникальные ID из ytest.csv и вероятности в диапазоне [0, 1]")

    n = len(dialogues)
    count = min(args.limit or n, n)
    indices = [round(i * (n - 1) / max(count - 1, 1)) for i in range(count)]
    errors, disagreements = [], 0
    start = time.monotonic()
    for processed, i in enumerate(indices, start=1):
        key, raw = dialogues[i]
        payload = {
            "messages": [{"participant_index": m["participant_index"], "text": m["text"]} for m in raw],
            "rel_pos": (i + 0.5) / n,
        }
        response = read(f"{base}/v1/predict", payload)
        if response["mode"] != "competition" or response["model_version"] != ready["version"]:
            raise RuntimeError("Версия модели изменилась во время проверки")
        probabilities = response["probabilities"]
        if len(probabilities) != 2 or not all(0 <= p <= 1 for p in probabilities):
            raise ValueError(f"Некорректный ответ для диалога с индексом {i}")
        for role, p in enumerate(probabilities):
            q = expected[ids[key, role]]
            errors.append(abs(p - q))
            disagreements += (p >= 0.5) != (q >= 0.5)
        if processed % 25 == 0:
            print(f"Проверено диалогов {processed}/{count}", flush=True)

    result = {
        "version": ready["version"], "dialogues": count, "participants": len(errors),
        "max_abs_error": max(errors), "mean_abs_error": statistics.fmean(errors),
        "p95_abs_error": sorted(errors)[math.ceil(0.95 * len(errors)) - 1],
        "errors_over_1e_4": sum(e > 1e-4 for e in errors),
        "threshold_disagreements_at_0_5": disagreements,
        "duration_seconds": round(time.monotonic() - start, 2),
    }
    output = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
