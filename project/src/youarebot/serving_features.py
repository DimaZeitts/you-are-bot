"""Общий контракт признаков для обучения, сервиса и мониторинга."""
import numpy as np

from .data import participant_rows
from .features import (MessageTable, encode_texts, join_by_participant, knn_features,
                       participant_embeddings, position_features, short_name, style_table)
from .models import MSG_AGG, add_partner

DRIFT_FEATURES = ("n_total", "n_mine", "len_mean", "lat_share", "echo_rate", "consec")


def build_context(dialogs, embs, texts, cfg):
    from .models import TextLR

    c1 = cfg["level1"]
    ce = c1["embeddings"]
    return dict(
        dialogs=dialogs, emb_X={m: participant_embeddings(dialogs, embs[m])[0] for m in ce["models"]},
        emb_S=participant_embeddings(dialogs, embs[ce["sim_model"]])[1],
        E_knn=embs[c1["knn"]["model"]], style=style_table(dialogs),
        messages=MessageTable(dialogs, c1["message_lr"]) if c1["message_lr"]["enabled"] else None,
        text_lr=TextLR(texts, cfg),
    )


def online_features(messages, rel_pos, state, cfg):
    from .models import message_predictions

    # Используем служебный ID, которого нет в обучающей выборке.
    dialog_id = "__live__"
    while dialog_id in state["knn_dialogs"]:
        dialog_id += "_"
    dialogs = {dialog_id: messages}
    query = participant_rows(dialogs, [(dialog_id, 0), (dialog_id, 1)])
    observed = query[list(DRIFT_FEATURES)].to_numpy().tolist()
    query["lr"] = state["text_model"].predict_proba(state["text_lr"].X(query))[:, 1]
    query["rel_pos"] = rel_pos
    c1 = cfg["level1"]
    pos = c1["position"]
    ref = state["reference"]
    query = query.join(position_features(ref, query, pos["bandwidths"], pos["prior_rate"], pos["prior_weight"]))
    query = add_partner(query, c1["partner_features"])

    ce, kc = c1["embeddings"], c1["knn"]
    texts = sorted({m["text"] for m in messages})
    vectors = {name: encode_texts(texts, name, "cpu", cfg["resources"]["embed_batch_size"])
               for name in sorted(set(ce["models"]) | {ce["sim_model"], kc["model"]})}
    embeddings = {name: participant_embeddings(dialogs, vectors[name])
                  for name in sorted(set(ce["models"]) | {ce["sim_model"]})}
    for name in ce["models"]:
        col = "e_" + short_name(name)
        query[col] = state["emb_lr"][name].predict_proba(embeddings[name][0].values)[:, 1]
        query["pt_" + col] = query[col].iloc[::-1].to_numpy()
    query = join_by_participant(embeddings[ce["sim_model"]][1], query)
    knn = knn_features(state["knn_dialogs"] | dialogs, vectors[kc["model"]] | state["knn_vectors"],
                       ref, query, kc["ks"], kc["temperature"])
    query = query.merge(knn, left_on=["dialog_id", "participant_index"], right_index=True, how="left")
    if c1["message_lr"]["enabled"]:
        table = MessageTable(dialogs, c1["message_lr"], state["message_vectorizers"])
        p = message_predictions(table, query, state["message_model"])
        for i, agg in enumerate(MSG_AGG):
            query["xm_" + agg] = p[:, i]
        for c in ("xm_mean", "xm_last"):
            query["pt_" + c] = query[c].iloc[::-1].to_numpy()
    query = join_by_participant(style_table(dialogs), query)
    return query[state["cols"]].to_numpy(dtype=np.float64), observed
