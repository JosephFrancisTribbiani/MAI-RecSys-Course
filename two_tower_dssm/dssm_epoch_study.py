"""Сравнение длительности обучения на неделе, предшествующей контролю курса."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dssm_training import (
    DATA_SHA256,
    AttentionQuery,
    TwoTower,
    build_histories,
    build_holdout,
    catalog_vectors,
    encode_catalog,
    inclusion_table,
    load_kion,
    time_split,
    train_network,
)


@torch.inference_mode()
def validation_scores(network, histories, holdout, genres):
    network.eval()
    vectors = catalog_vectors(network, genres)
    counts = {k: np.zeros(len(vectors), dtype=bool) for k in (10, 100)}
    recall = {k: 0.0 for k in counts}
    for start in range(0, len(holdout.users), 256):
        block = slice(start, start + 256)
        history = histories.before(holdout.starts[block], holdout.ends[block])
        scores = network.query(history) @ vectors.T
        rows, films = holdout.seen[block].nonzero()
        scores[rows, films] = -torch.inf
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :100]
        assert torch.isfinite(scores.gather(1, top)).all()
        top = top.cpu().numpy()
        hits = np.take_along_axis(holdout.gt[block].toarray(), top, axis=1)
        for k in counts:
            recall[k] += (hits[:, :k].sum(1) / holdout.denominator[block]).sum()
            counts[k][top[:, :k]] = True
    return {
        f"{metric}@{k}": float(value)
        for k in counts
        for metric, value in (
            ("Recall", recall[k] / len(holdout.users)),
            ("Coverage", counts[k].mean()),
        )
    }


def run_study(data_path, device):
    start, stop = pd.Timestamp("2021-08-09"), pd.Timestamp("2021-08-16")
    seed, batch_size, epochs = 42, 1024, 6
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    events, items = load_kion(data_path)
    train, week, vocab, truth, is_new_item, _ = time_split(events, start, stop)
    assert train.last_watch_dt.max() < start <= week.last_watch_dt.min()
    assert week.last_watch_dt.max() < stop
    _, genres, features, _ = encode_catalog(train, week, items, vocab, is_new_item)
    genre_tensor = torch.as_tensor(features, device=device)
    histories = build_histories(train, vocab, 20, device)
    holdout = build_holdout(train, truth, vocab, histories)
    initial = TwoTower(len(vocab), len(genres)).to(device)
    mean = copy.deepcopy(initial)
    corrected = copy.deepcopy(initial)
    log_q = inclusion_table(histories, len(vocab), batch_size)
    schedule, rows = [], []
    for key in ["mean_hybrid", "mean_hybrid_logq", "attention_hybrid"]:
        if key == "mean_hybrid":
            network = mean
        elif key == "mean_hybrid_logq":
            network = corrected
        else:
            network = AttentionQuery(initial).to(device)

        def measure(network, epoch, loss, steps):
            if epoch in (1, 3, 6):
                metrics = validation_scores(network, histories, holdout, genre_tensor)
                rows.append(dict(model=key, epoch=epoch, train_loss=loss, steps=steps, **metrics))
                print(key, epoch, metrics, flush=True)

        train_network(
            network,
            histories,
            genre_tensor,
            schedule,
            epochs=epochs,
            batch_size=batch_size,
            temperature=0.1,
            lr=0.002,
            replay=key != "mean_hybrid",
            log_q_by_size=log_q if key == "mean_hybrid_logq" else None,
            after_epoch=measure,
        )
    return {
        "train_before": str(start.date()),
        "validation_end_exclusive": str(stop.date()),
        "dataset_sha256": DATA_SHA256,
        "seed": seed,
        "batch_size": batch_size,
        "epochs_evaluated": [1, 3, 6],
        "users": len(holdout.users),
        "targets": len(truth),
        "catalog": len(vocab),
        "eligible_transitions": len(histories.eligible),
        "primary_metric": "Recall@100",
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/data_en.zip"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dssm_epoch_validation.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    study = run_study(args.data, torch.device(args.device))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(study, indent=2, ensure_ascii=False) + "\n")
