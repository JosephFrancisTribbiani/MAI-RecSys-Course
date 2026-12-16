"""Собрать учебный пул KION по сохранённым весам SASRec и двух башен на CPU."""

import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SEED, SAMPLE_SIZE, SOURCE_K = 42, 4096, 20
SOURCES = ("popular", "sasrec", "dssm")
WINDOWS = (("2021-08-16", "2021-08-19"), ("2021-08-19", "2021-08-22"))


def load_models(root, baseline):
    report = json.loads((root / "candidate_baselines/kion_comparison.json").read_bytes())
    pins = report["artifact_sha256"]
    with ZipFile(root / "transformer_candidates/artifacts/sasrec_kion.zip") as z:
        sm = json.loads(z.read("manifest.json"))
        assert sm["sha256"]["trained.pt"] == pins["sasrec_trained_pt"]
        sc = pd.read_csv(io.BytesIO(baseline.read_member(z, sm, "catalog.csv")))
        sas = torch.jit.load(
            io.BytesIO(baseline.read_member(z, sm, "trained.pt")), map_location="cpu"
        ).eval()
    with ZipFile(root / "two_tower_dssm/artifacts/dssm_kion.zip") as z:
        dm = json.loads(z.read("manifest.json"))
        assert dm["sha256"]["weights_trained.npz"] == pins["two_tower_base_weights"]
        assert dm["sha256"]["item_vectors_trained.npy"] == pins["two_tower_items"]
        dc = pd.read_csv(io.BytesIO(baseline.read_member(z, dm, "catalog.csv")))
        with np.load(
            io.BytesIO(baseline.read_member(z, dm, "weights_trained.npz")), allow_pickle=False
        ) as archive:
            state = {k: archive[k] for k in archive if k.startswith(("history_id.", "query_mlp."))}
        vectors = np.load(
            io.BytesIO(baseline.read_member(z, dm, "item_vectors_trained.npy")), allow_pickle=False
        )
    assert sm["test_start"] == dm["cutoff"] == WINDOWS[0][0]
    assert sm["dataset_sha256"] == dm["dataset_sha256"] == report["dataset_sha256"]
    for catalog in (sc, dc):
        assert catalog.item_id.is_unique and np.array_equal(
            catalog.code, np.arange(1, len(catalog) + 1)
        )
    return report, sm, dm, sc, dc, sas, state, vectors


def rank_sources(scores, seen):
    """Столбцы идут по item_id. Устойчивая сортировка разрешает ничьи одинаково."""
    ranks = []
    for values in scores:
        assert np.isfinite(values).all()
        masked = np.where(seen, -np.inf, values)
        order = np.argsort(-masked, axis=1, kind="stable")
        rank = np.empty(order.shape, dtype=np.uint16)
        np.put_along_axis(
            rank, order, np.arange(1, order.shape[1] + 1, dtype=np.uint16)[None, :], axis=1
        )
        ranks.append(rank)
    rows, cols = np.nonzero(np.minimum.reduce(ranks) <= SOURCE_K)
    assert not seen[rows, cols].any()
    return rows, cols, [r[rows, cols] for r in ranks]


@torch.inference_mode()
def build(root, data, output):
    sys.path.insert(0, str(root / "candidate_baselines"))
    import compare_kion as baseline

    report, sm, dm, sc, dc, sas, state, vectors = load_models(root, baseline)
    assert baseline.digest(data.read_bytes()) == report["dataset_sha256"]
    with ZipFile(data) as z, z.open("data_en/interactions.csv") as f:
        events = pd.read_csv(
            f,
            usecols=["user_id", "item_id", "last_watch_dt"],
            parse_dates=["last_watch_dt"],
            dtype={"user_id": "int32", "item_id": "int32"},
        )
    assert not events.duplicated(["user_id", "item_id"]).any()
    catalog = pd.Index(np.intersect1d(sc.item_id, dc.item_id))
    assert baseline.array_digest(catalog) == report["protocol"]["candidate_item_ids_sha256"]
    sas_ids, dual_ids = pd.Index(sc.item_id), pd.Index(dc.item_id)
    sas_cols, dual_cols = sas_ids.get_indexer(catalog), dual_ids.get_indexer(catalog)
    before_fit = events[events.last_watch_dt < WINDOWS[0][0]]
    assert np.array_equal(before_fit.item_id.value_counts().loc[dc.item_id], dc.train_count)
    recent = before_fit[
        before_fit.last_watch_dt.ge("2021-08-09") & before_fit.item_id.isin(catalog)
    ]
    eligible = np.sort(recent.user_id.unique())
    viewers = pd.Index(
        np.sort(np.random.default_rng(SEED).choice(eligible, SAMPLE_SIZE, replace=False))
    )
    events = events[events.user_id.isin(viewers)]
    pop_counts = dc.train_count.to_numpy(np.int32)[dual_cols]
    parts = []
    target_tables = []
    for split, (start, end) in enumerate(WINDOWS):
        past = events[events.last_watch_dt < start]
        histories = baseline.last_known(past, viewers, sas_ids, sm["history_length"])
        dual_histories = baseline.last_known(
            past, viewers, dual_ids, dm["config"]["history_length"]
        )
        dual_score = baseline.dual_scores(
            state, vectors[dual_cols], dual_histories, torch.device("cpu")
        )
        known = past[past.item_id.isin(catalog)]
        user_rows, item_cols = (
            viewers.get_indexer(known.user_id),
            catalog.get_indexer(known.item_id),
        )
        for left in range(0, len(viewers), 64):
            right = min(left + 64, len(viewers))
            _, sas_logits = sas(torch.from_numpy(histories[left:right]))
            scores = [
                np.broadcast_to(pop_counts, (right - left, len(catalog))),
                sas_logits.numpy()[:, sas_cols],
                dual_score(left, right).numpy(),
            ]
            seen = np.zeros(scores[0].shape, dtype=bool)
            in_batch = (left <= user_rows) & (user_rows < right)
            seen[user_rows[in_batch] - left, item_cols[in_batch]] = True
            rows, cols, ranks = rank_sources(scores, seen)
            batch = {
                "split": np.full(len(rows), split, dtype=np.uint8),
                "user_id": viewers.to_numpy()[left + rows],
                "item_id": catalog.to_numpy()[cols].astype(np.int32),
            }
            for name, score, ranks_ in zip(SOURCES, scores, ranks):
                batch[name] = score[rows, cols]
                batch["rank_" + name] = ranks_
            parts.append(pd.DataFrame(batch))
        # Метки присоединяются только после получения пула. Сохраняем также просмотры вне каталога.
        targets = events.loc[
            events.last_watch_dt.between(start, end, inclusive="left"), ["user_id", "item_id"]
        ].copy()
        targets["split"] = np.uint8(split)
        target_tables.append(targets)
    pairs = pd.concat(parts, ignore_index=True)
    targets = pd.concat(target_tables).sort_values(["split", "user_id", "item_id"])
    assert not pairs.duplicated(["split", "user_id", "item_id"]).any()
    counts = pairs.groupby(["split", "user_id"]).size()
    assert (
        len(counts) == 2 * SAMPLE_SIZE and counts.between(SOURCE_K, len(SOURCES) * SOURCE_K).all()
    )
    for source in SOURCES:
        in_top = pairs["rank_" + source] <= SOURCE_K
        assert (
            pairs[in_top]
            .groupby(["split", "user_id"])
            .size()
            .reindex(counts.index)
            .eq(SOURCE_K)
            .all()
        )
    meta = dict(
        schema_version=1,
        sources=SOURCES,
        source_k=SOURCE_K,
        windows=WINDOWS,
        seed=SEED,
        sample_users=SAMPLE_SIZE,
        eligible_users=len(eligible),
        catalog_size=len(catalog),
        users_sha256=baseline.array_digest(viewers),
        catalog_sha256=baseline.array_digest(catalog),
        dataset_sha256=report["dataset_sha256"],
        torch=str(torch.__version__),
        artifact_sha256={
            k: report["artifact_sha256"][k]
            for k in ("sasrec_trained_pt", "two_tower_base_weights", "two_tower_items")
        },
    )
    np.savez_compressed(
        output,
        manifest=json.dumps(meta),
        **{k: pairs[k].to_numpy() for k in pairs},
        **{"target_" + k: targets[k].to_numpy() for k in targets},
    )
    print(
        f"{output}: {len(pairs):,} пар, {len(targets):,} просмотров, {len(viewers):,} пользователей"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "artifacts/kion_ranking_pool.npz"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(args.root, args.data, args.output)
