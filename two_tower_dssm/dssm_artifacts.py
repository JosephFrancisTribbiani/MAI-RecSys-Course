"""Запись артефактов и проверка контрольных сумм для семинара DSSM."""

import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")


def npy_bytes(array):
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def state_bytes(network):
    buf = io.BytesIO()
    np.savez(buf, **{k: v.detach().cpu().numpy() for k, v in network.state_dict().items()})
    return buf.getvalue()


def array_sha(array):
    return hashlib.sha256(npy_bytes(array)).hexdigest()


def write_variant_record(key, quality, log, elapsed, vectors, order_hashes):
    return {
        **quality,
        "model": key,
        "epoch_log": log,
        "training_seconds": elapsed,
        "order_sha256": order_hashes,
        "item_vectors_sha256": array_sha(vectors.cpu().numpy()),
    }


def save_base(
    out,
    *,
    catalog,
    features,
    examples,
    cold_items,
    initial,
    model,
    history_sample,
    catalog_embeddings,
    config,
    dataset,
    cutoff,
    end,
    train_rows,
    eligible,
    steps,
    training_seconds,
    epoch_log,
    test_users,
    test_targets,
    genre_names,
    cold,
    metrics,
):
    url, dataset_hash = dataset
    device = history_sample.device
    with torch.inference_mode():
        query_embeddings = {
            "initial": initial.query(history_sample),
            "trained": model.query(history_sample),
        }

    manifest = {
        "schema_version": 1,
        "dataset_url": url,
        "dataset_sha256": dataset_hash,
        "cutoff": str(cutoff.date()),
        "end_exclusive": str(end.date()),
        "config": config,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "train_rows": train_rows,
        "eligible_transitions": eligible,
        "steps": steps,
        "training_seconds": training_seconds,
        "epoch_log": epoch_log,
        "test_users": test_users,
        "test_targets": test_targets,
        "catalog_size": len(catalog),
        "genre_names": genre_names,
        "cold": cold,
        "metrics": metrics,
        "sha256": {},
    }

    entries = {
        "catalog.csv": catalog.to_csv(index=False).encode("utf-8"),
        "genre_features.npy": npy_bytes(features),
        "examples.json": json_bytes(examples),
        "cold_items.json": json_bytes(cold_items),
    }
    for stage, network in [("initial", initial), ("trained", model)]:
        entries[f"weights_{stage}.npz"] = state_bytes(network)
        entries[f"item_vectors_{stage}.npy"] = npy_bytes(catalog_embeddings[stage].cpu().numpy())
        entries[f"query_vectors_{stage}.npy"] = npy_bytes(query_embeddings[stage].cpu().numpy())
    manifest["sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
    entries["manifest.json"] = json_bytes(manifest)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        temp_zip = Path(tmp.name)
    try:
        with ZipFile(temp_zip, "w", compression=ZIP_DEFLATED) as z:
            for name, data in entries.items():
                z.writestr(name, data)
        with ZipFile(temp_zip) as z:
            assert all(
                hashlib.sha256(z.read(k)).hexdigest() == v for k, v in manifest["sha256"].items()
            )
        temp_zip.replace(out)
    finally:
        temp_zip.unlink(missing_ok=True)
    print(
        "Артефакт для семинара:",
        out,
        "·",
        round(out.stat().st_size / 1024**2, 1),
        "МиБ",
    )
    return manifest


def save_variants(out, manifest, results, attention_example, same_genres_example):
    protocol = {
        **manifest["config"],
        "cutoff": manifest["cutoff"],
        "end_exclusive": manifest["end_exclusive"],
        "users": manifest["test_users"],
        "targets": manifest["test_targets"],
        "catalog_size": manifest["catalog_size"],
        "train_rows": manifest["train_rows"],
        "eligible_transitions": manifest["eligible_transitions"],
        "steps": manifest["steps"],
        "device": manifest["hardware"],
        "torch_version": str(torch.__version__),
        "filter": "all seen films",
        "tie_break": "ascending internal code",
        "ranking": "exact top10",
        "ann": False,
        "batch_candidates": "unique target IDs",
        "time_rule": "strictly earlier dates; last 20 events",
        "evaluation": "warm users and train-known items; macro Recall/HitRate/MAP@10",
        "order_source": "same three saved epoch permutations",
        "initialization": "shared weights copied from base before training; zero attention gate",
    }
    family = {
        "schema_version": 1,
        "dataset_url": manifest["dataset_url"],
        "dataset_sha256": manifest["dataset_sha256"],
        "base_item_vectors_sha256": manifest["sha256"]["item_vectors_trained.npy"],
        "protocol": protocol,
        "results": results,
        "attention_example": attention_example,
        "same_genres_example": same_genres_example,
    }
    assert results[0]["item_vectors_sha256"] == family["base_item_vectors_sha256"]
    variants_path = out.with_name("dssm_variants.json")
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        tmp.write(json_bytes(family))
        pending = Path(tmp.name)
    try:
        pending.replace(variants_path)
    finally:
        pending.unlink(missing_ok=True)
    print("Результаты трёх моделей:", variants_path)


def save_variant_vectors(out, variants, results, catalog_vectors):
    inference_arrays = {}
    reference_hashes = {r["model"]: r["item_vectors_sha256"] for r in results}
    for key, net in variants.items():
        vectors = catalog_vectors(net).cpu().numpy()
        assert array_sha(vectors) == reference_hashes[key]
        inference_arrays[f"{key}.item_vectors"] = vectors
        for name, parameter in net.named_parameters():
            if name.startswith(("history_id.", "query_mlp.", "gate.")):
                inference_arrays[f"{key}.{name}"] = parameter.detach().cpu().numpy()
    inference_path = out.with_name("dssm_variant_inference.npz")
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        np.savez_compressed(pending, **inference_arrays)
        with np.load(pending, allow_pickle=False) as saved:
            assert set(saved.files) == set(inference_arrays)
            for key in variants:
                assert array_sha(saved[f"{key}.item_vectors"]) == reference_hashes[key]
        pending.replace(inference_path)
    finally:
        pending.unlink(missing_ok=True)
    print("Веса двух вариантов и векторы фильмов:", inference_path)


def save_logq(
    out,
    logq_model,
    logq_vectors,
    manifest,
    logq_steps,
    order_hashes,
    epoch_log,
    logq_log,
    native_pair,
):
    logq_arrays = {"item_vectors": logq_vectors.cpu().numpy()}
    for name, parameter in logq_model.named_parameters():
        if name.startswith(("history_id.", "query_mlp.")):
            logq_arrays[name] = parameter.detach().cpu().numpy()

    logq_manifest = {
        "schema_version": 1,
        "model": "mean_hybrid_logq",
        "dataset_sha256": manifest["dataset_sha256"],
        "base_weights_sha256": manifest["sha256"]["weights_trained.npz"],
        "initial_weights_sha256": manifest["sha256"]["weights_initial.npz"],
        "base_item_vectors_sha256": manifest["sha256"]["item_vectors_trained.npy"],
        "catalog_sha256": manifest["sha256"]["catalog.csv"],
        "item_vectors_sha256": array_sha(logq_arrays["item_vectors"]),
        "seed": manifest["config"]["seed"],
        "cutoff": manifest["cutoff"],
        "end_exclusive": manifest["end_exclusive"],
        "training_rows": manifest["eligible_transitions"],
        "steps": logq_steps,
        "order_sha256": order_hashes,
        "epoch_logs": {"mean_hybrid": epoch_log, "mean_hybrid_logq": logq_log},
        "training": "subtract log(1-(1-p)**B) for unique target columns",
        "inference": "cosine",
        "native_catalog_size": manifest["catalog_size"],
        "native_metrics": native_pair,
    }
    logq_path = out.with_name("dssm_logq_inference.npz")
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        np.savez_compressed(pending, manifest=json.dumps(logq_manifest), **logq_arrays)
        with np.load(pending, allow_pickle=False) as saved:
            assert saved["item_vectors"].shape == (
                manifest["catalog_size"],
                manifest["config"]["dimension"],
            )
            assert array_sha(saved["item_vectors"]) == logq_manifest["item_vectors_sha256"]
        pending.replace(logq_path)
    finally:
        pending.unlink(missing_ok=True)
    print("Башни с logQ и метрики двух прогонов:", logq_path)
