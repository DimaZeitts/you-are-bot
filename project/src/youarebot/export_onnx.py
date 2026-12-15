"""Экспорт всех моделей второго уровня вместе с блендом и калибровкой."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from .serving_features import DRIFT_FEATURES


def lightgbm_node(booster, source, output):
    """Переносит числовые ветвления и сырые значения листьев LightGBM в ONNX."""
    model = booster.dump_model()
    classes = model["num_class"]
    objective = model["objective"].split()[0]
    if objective not in {"binary", "multiclass"} or model["average_output"]:
        raise ValueError(f"unsupported LightGBM objective or boosting mode: {objective}")
    attrs = {f"nodes_{key}": [] for key in
             ("treeids", "nodeids", "featureids", "modes", "truenodeids", "falsenodeids", "missing_value_tracks_true")}
    thresholds, weights = [], []
    targets = {f"target_{key}": [] for key in ("treeids", "nodeids", "ids")}

    def visit(tree, tree_id, node_id):
        leaf = "leaf_value" in tree
        index = len(thresholds)
        threshold = 0.0 if leaf else float(tree["threshold"])
        if not leaf and (tree["decision_type"] != "<=" or tree["missing_type"] == "Zero"):
            raise ValueError("ONNX export requires numeric splits with zero_as_missing disabled")
        missing_left = not leaf and (tree["default_left"] if tree["missing_type"] == "NaN" else 0 <= threshold)
        values = (tree_id, node_id, 0 if leaf else tree["split_feature"], "LEAF" if leaf else "BRANCH_LEQ",
                  0, 0, int(missing_left))
        for key, value in zip(attrs, values):
            attrs[key].append(value)
        thresholds.append(threshold)
        if leaf:
            for key, value in zip(targets, (tree_id, node_id, tree_id % classes)):
                targets[key].append(value)
            weights.append(tree["leaf_value"])
            return node_id + 1
        left = node_id + 1
        right = visit(tree["left_child"], tree_id, left)
        attrs["nodes_truenodeids"][index] = left
        attrs["nodes_falsenodeids"][index] = right
        return visit(tree["right_child"], tree_id, right)

    for i, tree in enumerate(model["tree_info"]):
        visit(tree["tree_structure"], i, 0)
    return helper.make_node(
        "TreeEnsembleRegressor", [source], [output], domain="ai.onnx.ml", n_targets=classes,
        nodes_values_as_tensor=numpy_helper.from_array(np.asarray(thresholds, dtype=np.float64)),
        target_weights_as_tensor=numpy_helper.from_array(np.asarray(weights, dtype=np.float64)),
        **attrs, **targets,
    )


def export_graph(state, cfg):
    nodes, initializers = [], []
    own = state.get("own", [])

    def const(name, values, dtype=np.float32):
        initializers.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
        return name

    def op(kind, inputs, output, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    def trees(group, source, prob_indices):
        outputs = []
        for i, booster in enumerate(state[group]):
            name = f"{group}_{i}"
            nodes.append(lightgbm_node(booster, source, name + "_raw"))
            if group == "participant":
                scaled = op("Mul", [name + "_raw", const(name + "_sigmoid", float(booster.params.get("sigmoid", 1)))],
                            name + "_scaled")
                outputs.append(op("Sigmoid", [scaled], name + "_prob"))
            else:
                probs = op("Softmax", [name + "_raw"], name + "_softmax", axis=1)
                outputs.append(op("Gather", [probs, prob_indices], name + "_prob", axis=1))
        return op("Mean", outputs, group + "_mean")

    participant = trees("participant", "features", None)
    score = op("Reshape", [participant, const("two_scores", [2], np.int64)], "participant_scores")
    if own:
        own_indices = const("own_indices", [state["cols"].index(c) for c in own], np.int64)
        selected = op("Gather", ["features", own_indices], "own", axis=1)
        dialog_input = op("Reshape", [selected, const("dialog_shape", [1, len(own) * 2], np.int64)], "dialog_features")
        dialog = trees("dialog", dialog_input, const("roles", [1, 2], np.int64))
        dscore = op("Reshape", [dialog, "two_scores"], "dialog_scores")
        weight = cfg["level2"]["dialog_model"]["weight"]
        score = op("Add", [op("Mul", [score, const("wp", 1 - weight)], "weighted_participant"),
                           op("Mul", [dscore, const("wd", weight)], "weighted_dialog")], "blend")
    temperature = cfg["calibration"]["temperature"]
    if temperature != 1.0:
        score = op("Clip", [score, const("min_p", 1e-6), const("max_p", 1 - 1e-6)], "clipped")
        complement = op("Sub", [const("one", 1), score], "complement")
        odds = op("Div", [score, complement], "odds")
        logit = op("Log", [odds], "logit")
        scaled = op("Div", [logit, const("temperature", temperature)], "scaled")
        op("Sigmoid", [scaled], "probabilities")
    else:
        op("Identity", [score], "probabilities")

    graph = helper.make_graph(nodes, "you_are_bot", [
        helper.make_tensor_value_info("features", TensorProto.DOUBLE, [2, len(state["cols"])])
    ], [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [2])], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15), helper.make_opsetid("ai.onnx.ml", 3)],
                              producer_name="you-are-bot", ir_version=8)
    onnx.checker.check_model(model)
    return model


def reference_profile(train):
    profile = {}
    for name in DRIFT_FEATURES:
        values = train[name].to_numpy()
        cuts = np.unique(np.quantile(values, np.arange(0.1, 1, 0.1))).tolist()
        counts = np.bincount(np.searchsorted(cuts, values, side="left"), minlength=len(cuts) + 1)
        profile[name] = {"cuts": cuts, "counts": counts.tolist()}
    return profile


def publish_release(path, fitted, cfg, train, expected, mode):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"Укажите новую папку релиза: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    model = export_graph(fitted, cfg)
    model_bytes = model.SerializeToString()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, opts, providers=["CPUExecutionProvider"])
    x = fitted["validation"]
    actual = np.concatenate([session.run(["probabilities"], {"features": pair})[0]
                             for pair in x.reshape(-1, 2, x.shape[-1])])
    error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=1e-4, rtol=0):
        raise ValueError(f"ONNX parity failed: max_abs_error={error:.6g}")
    state = {k: v for k, v in fitted.items() if k not in {"participant", "dialog", "own", "validation"}}

    tmp = Path(tempfile.mkdtemp(prefix=".release-", dir=path.parent))
    try:
        joblib.dump({"state": state, "config": cfg}, tmp / "features.joblib", compress=3)
        payload = (tmp / "features.joblib").read_bytes()
        digest = hashlib.sha256(model_bytes + payload).hexdigest()
        version = str(int(digest[:15], 16))
        repo = tmp / "models" / "youarebot"
        (repo / version).mkdir(parents=True)
        (repo / version / "model.onnx").write_bytes(model_bytes)
        (repo / "config.pbtxt").write_text(f"""
name: "youarebot"
backend: "onnxruntime"
max_batch_size: 0
input [{{ name: "features" data_type: TYPE_FP64 dims: [2, {x.shape[1]}] }}]
output [{{ name: "probabilities" data_type: TYPE_FP32 dims: [2] }}]
instance_group [{{ kind: KIND_CPU count: 1 }}]
parameters {{ key: "intra_op_thread_count" value: {{ string_value: "2" }} }}
parameters {{ key: "inter_op_thread_count" value: {{ string_value: "1" }} }}
""".lstrip())
        manifest = {"version": version, "mode": mode, "features": x.shape[1], "sha256": digest,
                    "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(), "validation_rows": len(actual),
                    "max_abs_error": error}
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (tmp / "reference.json").write_text(json.dumps(reference_profile(train), indent=2) + "\n")
        tmp.chmod(0o755)
        os.rename(tmp, path)
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True, help="обучить на синтетических диалогах")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .demo import train_demo

    print(json.dumps(train_demo(args.output), indent=2))


if __name__ == "__main__":
    main()
