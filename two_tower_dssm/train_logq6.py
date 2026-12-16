"""Обучить logQ шесть эпох и проверить, что первые три совпали с моделью курса."""

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from dssm_artifacts import array_sha, state_bytes
from dssm_training import (
    DATA_SHA256,
    TwoTower,
    build_histories,
    catalog_vectors,
    inclusion_table,
    load_kion,
    train_network,
)


def export_towers(model, genres):
    model.eval()
    with torch.inference_mode():
        vectors = catalog_vectors(model, genres).cpu().numpy()
    return {
        "item_vectors": vectors,
        **{
            name: p.detach().cpu().numpy()
            for name, p in model.named_parameters()
            if name.startswith(("history_id.", "query_mlp."))
        },
    }


def train_six_epochs(data_path, artifacts, output, device):
    reference = artifacts / "dssm_logq_inference.npz"
    with ZipFile(artifacts / "dssm_kion.zip") as archive:
        base = json.loads(archive.read("manifest.json"))
        catalog = archive.read("catalog.csv")
        assert hashlib.sha256(catalog).hexdigest() == base["sha256"]["catalog.csv"]
        vocab = pd.Index(pd.read_csv(io.BytesIO(catalog)).item_id)
        feature_bytes = archive.read("genre_features.npy")
        assert hashlib.sha256(feature_bytes).hexdigest() == base["sha256"]["genre_features.npy"]
        genres = torch.as_tensor(
            np.load(io.BytesIO(feature_bytes), allow_pickle=False), device=device
        )
    with np.load(reference, allow_pickle=False) as saved:
        ref = json.loads(saved["manifest"].item())
    assert (
        ref["model"] == "mean_hybrid_logq"
        and base["dataset_sha256"] == ref["dataset_sha256"] == DATA_SHA256
    )
    assert ref["catalog_sha256"] == base["sha256"]["catalog.csv"]
    cfg = base["config"]
    events, _ = load_kion(data_path)
    train = events.loc[events.last_watch_dt < pd.Timestamp(base["cutoff"])].sort_values(
        ["user_id", "last_watch_dt"], kind="stable", ignore_index=True
    )
    np.testing.assert_array_equal(vocab, np.sort(train.item_id.unique()))
    histories = build_histories(train, vocab, cfg["history_length"], device)
    assert len(histories.eligible) == base["eligible_transitions"] == ref["training_rows"]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(6)
    model = TwoTower(len(vocab), genres.shape[1], cfg["dimension"], cfg["id_dropout"]).to(device)
    assert hashlib.sha256(state_bytes(model)).hexdigest() == ref["initial_weights_sha256"]
    schedule = []

    def verify_epoch_three(network, epoch, loss, steps):
        if epoch != 3:
            return
        assert steps == ref["steps"]
        hashes = [array_sha(order.numpy()) for order, _ in schedule]
        assert hashes == ref["order_sha256"], (
            "Первые три перестановки батчей отличаются от контрольных."
        )
        with np.load(reference, allow_pickle=False) as saved:
            for name, array in export_towers(network, genres).items():
                np.testing.assert_array_equal(array, saved[name], err_msg=f"Третья эпоха: {name}")
        print("Третья эпоха совпала с исходными башнями и векторами фильмов.")

    log, steps, _ = train_network(
        model,
        histories,
        genres,
        schedule,
        epochs=6,
        batch_size=cfg["batch_size"],
        temperature=cfg["temperature"],
        lr=cfg["lr"],
        log_q_by_size=inclusion_table(histories, len(vocab), cfg["batch_size"]),
        after_epoch=verify_epoch_three,
    )
    arrays = export_towers(model, genres)
    assert steps == 2 * ref["steps"]
    receipt = {
        key: ref[key]
        for key in (
            "schema_version",
            "dataset_sha256",
            "base_weights_sha256",
            "initial_weights_sha256",
            "base_item_vectors_sha256",
            "catalog_sha256",
            "seed",
            "cutoff",
            "end_exclusive",
            "training_rows",
            "training",
            "inference",
            "native_catalog_size",
        )
    }
    receipt.update(
        model="mean_hybrid_logq6",
        steps=steps,
        config={**cfg, "epochs": 6},
        epoch_logs={"mean_hybrid_logq6": log},
        order_sha256=[array_sha(o.numpy()) for o, _ in schedule],
        item_vectors_sha256=array_sha(arrays["item_vectors"]),
        epoch3_item_vectors_sha256=ref["item_vectors_sha256"],
        logq3_inference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        torch_version=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        np.savez_compressed(pending, manifest=json.dumps(receipt), **arrays)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print("Сохранены веса для оценки по общему каталогу:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/data_en.zip"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dssm_logq6_inference.npz"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train_six_epochs(args.data, args.artifacts, args.output, torch.device(args.device))
