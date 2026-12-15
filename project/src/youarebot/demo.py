"""Воспроизводимые синтетические данные для smoke-теста контура."""
from .config import ROOT, limit_threads, load_config
from .data import participant_rows
from .features import encode_texts
from .models import run_stack
from .serving_features import build_context


def example(i):
    human = ["Привет, как дела?", "Пойдем гулять?", "Я просто проверяю чат.", "Что читаешь сегодня?"]
    role = (i % 3) - 1
    messages = []
    for j in range(3 + i % 4):
        participant = j % 2
        text = human[(i + j) % len(human)]
        if participant == role:
            text = messages[-1]["text"] if messages and i % 2 else "Здравствуйте! Чем могу помочь?"
        messages.append({"participant_index": participant, "text": text})
    return messages, [int(role == 0), int(role == 1)]


def train_demo(path):
    from .export_onnx import publish_release

    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg["resources"].update(threads=1, embed_device="cpu")
    limit_threads(1)
    cfg["level1"]["n_inner"] = 3
    cfg["level1"]["embeddings"].update(models=["demo-hash"], sim_model="demo-hash")
    cfg["level1"]["knn"]["model"] = "demo-hash"
    cfg["level2"].update(n_seeds=1, num_boost_round=25)
    cfg["level2"]["dialog_model"]["num_boost_round"] = 25
    cfg["bagging"]["inner_seeds"] = [0, 1]
    cases = {f"demo-{i}": example(i) for i in range(144)}
    dialogs = {key: pair[0] for key, pair in cases.items()}
    table = participant_rows(dialogs, [(key, p) for key in dialogs for p in (0, 1)])
    table["y"] = [p for _, labels in cases.values() for p in labels]
    texts = sorted({m["text"] for ms in dialogs.values() for m in ms})
    embs = {"demo-hash": encode_texts(texts, "demo-hash", "cpu", 64)}
    ctx = build_context(dialogs, embs, table.text_mine.values, cfg)
    state = {}
    tr, te = table.iloc[:240], table.iloc[240:]
    pred, _ = run_stack(tr, te, ctx, cfg, state)
    return publish_release(path, state, cfg, tr, pred, mode="demo")
