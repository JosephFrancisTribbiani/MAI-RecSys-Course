"""Проверка двух способов закодировать историю на общей контрольной неделе KION."""

import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from dssm_training import DATA_SHA256, catalog_vectors
from train_sasrec_logq import build_model


def by_popularity(stats, counts, users):
    """Места, разные фильмы и попадания по группам популярности до контрольной недели."""
    result = {}
    for lo, hi in [(1, 10), (10, 100), (100, 1000), (1000, 10000), (10000, np.inf)]:
        group = (counts >= lo) & (counts < hi)
        key = f"{lo}-{hi - 1}" if hi != np.inf else "10000+"
        result[key] = dict(
            distinct=int((stats.slots[group] > 0).sum()),
            slots=int(stats.slots[group].sum()),
            hits=int(stats.hits[group].sum()),
            recall_contribution=float(stats.hit_credit[group].sum() / users),
        )
    return result


def verify_recall(ranked, split, metrics):
    """Ещё раз считаем Recall через пересечение разреженных матриц рекомендаций и таргетов."""
    from scipy.sparse import csr_matrix

    result = {}
    n_users, n_items = split.targets.shape
    for k in (10, 100):
        columns = ranked[:, :k].ravel()
        offsets = np.arange(n_users + 1) * k
        matrix = csr_matrix(
            (np.ones(columns.size, dtype=bool), columns, offsets), shape=(n_users, n_items)
        )
        matrix.sum_duplicates()
        assert matrix.nnz == n_users * k and matrix.multiply(split.seen).nnz == 0
        np.testing.assert_allclose(
            np.count_nonzero(matrix.getnnz(axis=0)) / n_items,
            metrics[f"Coverage@{k}"],
            rtol=0,
            atol=1e-12,
        )
        hits = matrix.multiply(split.targets).getnnz(axis=1)
        recall = hits / split.target_counts
        np.testing.assert_allclose(recall.mean(), metrics[f"Recall@{k}"], rtol=0, atol=1e-12)
        result[k] = recall
    return result


def compare_lengths(histories, mean, sasrec):
    """Сравниваем модели попарно. Учитываем только просмотры, которые попали в окно."""
    lengths = (histories != 0).sum(axis=1)
    groups = {
        "all": lengths > 0,
        "1": lengths == 1,
        "2–4": (lengths >= 2) & (lengths < 5),
        "5–9": (lengths >= 5) & (lengths < 10),
        "10–19": (lengths >= 10) & (lengths < 20),
        "20": lengths == 20,
    }
    results = {}
    for group, mask in groups.items():
        row = {"users": int(mask.sum())}
        for k in (10, 100):
            a, b = mean[k][mask], sasrec[k][mask]
            delta = b - a
            # Приближённый парный интервал по пользователям для фиксированных моделей.
            radius = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
            row[f"Recall@{k}"] = dict(
                mean=a.mean(),
                sasrec=b.mean(),
                delta=delta.mean(),
                ci95=[delta.mean() - radius, delta.mean() + radius],
            )
        results[group] = row
    assert sum(v["users"] for k, v in results.items() if k != "all") == len(histories)
    return results


@torch.inference_mode()
def evaluate(root, data, checkpoint, device):
    # Берём тот же сплит и те же функции расчёта, что и в общей таблице.
    sys.path.insert(0, str(root / "candidate_baselines"))
    import compare_kion as common

    report = json.loads((root / "candidate_baselines/kion_comparison.json").read_text())
    target = next(x for x in report["results"] if x["model"] == "mean_hybrid_logq6")
    artifacts = root / "two_tower_dssm/artifacts"
    with ZipFile(artifacts / "dssm_kion.zip") as z:
        dm = json.loads(z.read("manifest.json"))
        dc = pd.read_csv(io.BytesIO(common.read_member(z, dm, "catalog.csv")))
        features = np.load(io.BytesIO(common.read_member(z, dm, "genre_features.npy")))
        genres = torch.as_tensor(features, device=device)
    with ZipFile(root / "transformer_candidates/artifacts/sasrec_kion.zip") as z:
        sm = json.loads(z.read("manifest.json"))
        sc = pd.read_csv(io.BytesIO(common.read_member(z, sm, "catalog.csv")))
    assert common.digest(data.read_bytes()) == report["dataset_sha256"] == DATA_SHA256
    assert dm["dataset_sha256"] == sm["dataset_sha256"] == DATA_SHA256
    split, viewers, _, _, histories = common.prepare(
        data, sc, dc, sm["history_length"], dm["config"]["history_length"]
    )
    assert split.protocol == report["protocol"]
    columns = split.candidate_columns
    counts = dc.train_count.to_numpy()[columns]
    reference = artifacts / "dssm_logq6_inference.npz"
    ref_hash = common.digest(reference.read_bytes())
    assert ref_hash == report["artifact_sha256"]["two_tower_logq6_inference"]
    with np.load(reference, allow_pickle=False) as z:
        ref = json.loads(z["manifest"].item())
        state = {k: z[k] for k in z.files if k.startswith(("history_id.", "query_mlp."))}
        mean_scores = common.dual_scores(state, z["item_vectors"][columns], histories, device)

    with np.load(checkpoint, allow_pickle=False) as z:
        meta = json.loads(z["manifest"].item())
        assert meta["reference_sha256"] == ref_hash
        for key in ["config", "catalog_sha256", "order_sha256", "steps", "training_rows"]:
            assert meta[key] == ref[key]
        assert meta["model"] == "sasrec_history_logq6" and meta["dataset_sha256"] == DATA_SHA256
        assert meta["catalog_sha256"] == dm["sha256"]["catalog.csv"]
        model = build_model(meta["config"], len(dc), genres.shape[1])
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != "manifest"})
        model.to(device).eval()
    table = catalog_vectors(model, genres)[torch.as_tensor(columns, device=device)]

    def sequence_scores(start, stop):
        x = torch.as_tensor(histories[start:stop], device=device)
        return model.query(x) @ table.T

    # Обе модели выдают косинусы. Поправка logQ нужна только при обучении.
    class RankedLists(common.ItemStats):
        def __init__(self):
            super().__init__(len(columns))
            self.batches = []

        def update(self, ranked, hits, n_targets):
            self.batches.append(ranked.astype(np.int32))
            super().update(ranked, hits, n_targets)

    per_user = []
    results = []
    for name, predict in [(ref["model"], mean_scores), (meta["model"], sequence_scores)]:
        stats = RankedLists()
        metrics = common.measure(predict, split, item_stats=stats)
        per_user.append(verify_recall(np.concatenate(stats.batches), split, metrics))
        if name == ref["model"]:
            for key, value in metrics.items():
                np.testing.assert_allclose(value, target[key], rtol=0, atol=1e-10)
        groups = by_popularity(stats, counts, len(viewers))
        assert sum(g["slots"] for g in groups.values()) == len(viewers) * 100
        assert sum(g["distinct"] for g in groups.values()) == metrics["distinct_items@100"]
        np.testing.assert_allclose(
            sum(g["recall_contribution"] for g in groups.values()), metrics["Recall@100"]
        )
        print(name, metrics, "1–9:", groups["1-9"], flush=True)
        results.append(dict(model=name, **metrics, popularity_at_100=groups))
    return dict(
        training=meta,
        checkpoint_sha256=common.digest(checkpoint.read_bytes()),
        protocol=split.protocol,
        results=results,
        history_lengths=compare_lengths(histories, *per_user),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path, default=Path("data/data_en.zip"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/sasrec_logq6.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sasrec_logq6.json"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    result = evaluate(args.root, args.data, args.checkpoint, torch.device("cuda"))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
