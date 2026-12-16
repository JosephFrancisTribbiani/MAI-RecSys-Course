"""Полная проверка четырёх вариантов признаков на KION. Команды запуска в README."""

import argparse
import json
import sys
import warnings
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
import torch
from build_ranking_pool import ROOT, SEED, SOURCE_K, SOURCES, WINDOWS, load_models
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(ROOT / "candidate_baselines"))
import compare_kion as baseline

VARIANTS = ("raw", "std", "log", "ple")
DRAWS = 10_000


def union_top(scores, seen_rows, seen_cols, k=SOURCE_K):
    """Столбцы идут по item_id. При равном скоре первым идёт меньший ID."""
    device = scores[0].device
    flags = torch.zeros_like(scores[0], dtype=torch.uint8)
    ii = torch.as_tensor(seen_rows, device=device, dtype=torch.long)
    jj = torch.as_tensor(seen_cols, device=device, dtype=torch.long)
    for j, score in enumerate(scores):
        masked = score.clone()
        masked[ii, jj] = -torch.inf
        top = torch.argsort(masked, dim=1, descending=True, stable=True)[:, :k]
        flags.scatter_(1, top, flags.gather(1, top) + (1 << j))
    assert not flags[ii, jj].any()
    row, col = torch.nonzero(flags, as_tuple=True)
    bits = flags[row, col].cpu().numpy()
    binary = (bits[:, None] >> np.arange(len(scores), dtype=np.uint8)) & 1
    assert np.all(binary.sum(axis=0) == k * len(scores[0]))
    return row.cpu().numpy(), col.cpu().numpy(), binary


def read_events(data, report):
    assert baseline.digest(data.read_bytes()) == report["dataset_sha256"]
    with ZipFile(data) as z, z.open("data_en/interactions.csv") as f:
        events = pd.read_csv(
            f,
            usecols=["user_id", "item_id", "last_watch_dt"],
            parse_dates=["last_watch_dt"],
            dtype={"user_id": "int32", "item_id": "int32"},
        )
    assert not events.duplicated(["user_id", "item_id"]).any()
    return events


def select_groups(events, catalog, sample_path):
    train_start, test_start = [start for start, _ in WINDOWS]
    known = events[events.item_id.isin(catalog)]
    before = known[known.last_watch_dt < train_start]
    warm = np.sort(before.user_id.unique())
    active = np.sort(before.loc[before.last_watch_dt >= "2021-08-09", "user_id"].unique())
    rolling = np.sort(known.loc[known.last_watch_dt < test_start, "user_id"].unique())
    with np.load(sample_path, allow_pickle=False) as archive:
        pilot = np.unique(archive["user_id"])
        saved = json.loads(archive["manifest"].item())
    check = np.sort(np.random.default_rng(SEED).choice(active, len(pilot), replace=False))
    assert np.array_equal(check, pilot)
    assert baseline.array_digest(pilot) == saved["users_sha256"]
    return {"pilot": pilot, "active": active, "warm": warm, "rolling": rolling}


def matrix(pairs, users, items):
    known = pairs[pairs.item_id.isin(items) & pairs.user_id.isin(users)]
    row, col = users.get_indexer(known.user_id), items.get_indexer(known.item_id)
    return csr_matrix(
        (np.ones(len(row), dtype=np.uint8), (row, col)), shape=(len(users), len(items))
    )


@torch.inference_mode()
def prepare(data, cache, device, batch=1024):
    """Считаем обучение для всей когорты. На проверке нужны только строки с таргетами."""
    report, sm, dm, sc, dc, sas, state, vectors = load_models(ROOT, baseline)
    events = read_events(data, report)
    sas_ids, dual_ids = pd.Index(sc.item_id), pd.Index(dc.item_id)
    catalog = pd.Index(np.intersect1d(sas_ids, dual_ids))
    assert baseline.array_digest(catalog) == report["protocol"]["candidate_item_ids_sha256"]
    groups = select_groups(events, catalog, ROOT / "two_tower_dssm/artifacts/kion_ranking_pool.npz")
    before = events[events.last_watch_dt < WINDOWS[0][0]]
    assert np.array_equal(before.item_id.value_counts().loc[dc.item_id], dc.train_count)
    assert set(sas_ids) == set(catalog)
    cols = dual_ids.get_indexer(catalog)
    counts = dc.train_count.to_numpy(np.int32)[cols]
    pop = torch.as_tensor(counts, dtype=torch.float32, device=device)
    sas = sas.to(device)
    sas_cols = torch.as_tensor(sas_ids.get_indexer(catalog), device=device)
    cache.mkdir(parents=True, exist_ok=True)
    print("Когорты", {k: len(v) for k, v in groups.items()})
    for split, (start, end) in enumerate(WINDOWS):
        past = events[events.last_watch_dt < start]
        targets = events[events.last_watch_dt.between(start, end, inclusive="left")]
        users = pd.Index(
            groups["warm"]
            if split == 0
            else np.intersect1d(groups["rolling"], targets.user_id.unique())
        )
        seen, labels = (matrix(df, users, catalog) for df in (past, targets))
        target_counts = targets.groupby("user_id").size().reindex(users, fill_value=0).to_numpy()
        if split:
            assert target_counts.min() > 0
        hs = baseline.last_known(past, users, sas_ids, sm["history_length"])
        hd = baseline.last_known(past, users, dual_ids, dm["config"]["history_length"])
        dual = baseline.dual_scores(state, vectors[cols], hd, device)
        parts = []
        for left in range(0, len(users), batch):
            right = min(left + batch, len(users))
            _, logits = sas(torch.as_tensor(hs[left:right], device=device))
            scores = [
                pop.expand(right - left, -1),
                logits[:, sas_cols],
                dual(left, right),
            ]
            row, col, flags = union_top(scores, *seen[left:right].nonzero())
            values = torch.stack([x[row, col] for x in scores], dim=1).cpu().numpy()
            assert np.isfinite(values).all()
            assert np.all(np.bincount(row, minlength=right - left) >= SOURCE_K)
            parts.append((row.astype(np.int32) + left, col.astype(np.int32), values, flags))
            if left == 0 or (left // batch + 1) % 100 == 0:
                print("Окно", split, right, "/", len(users))
        row, col, values, flags = [np.concatenate(part) for part in zip(*parts)]
        del parts
        assert np.all((np.diff(row) > 0) | ((np.diff(row) == 0) & (np.diff(col) > 0)))
        assert not np.asarray(seen[row, col]).any()
        view = labels[row, col].A1
        print(
            "Пул",
            split,
            len(users),
            len(row),
            int(view.sum()),
            int(target_counts.sum()),
        )
        folder = cache / str(split)
        folder.mkdir(exist_ok=True)
        for key, arr in {
            "users": users.to_numpy(),
            "row": row,
            "items": catalog.to_numpy()[col],
            "scores": values,
            "flags": flags,
            "view": view,
            "counts": target_counts,
        }.items():
            np.save(folder / (key + ".npy"), arr, allow_pickle=False)
        del row, col, flags, values, view, labels, seen
    # Для пользователей без доступной истории все варианты возвращают один top-10 Popular.
    cold = pd.Index(np.setdiff1d(targets.user_id.unique(), groups["rolling"]))
    pop_top = catalog[np.argsort(-counts, kind="stable")[:10]]
    cold_labels = matrix(targets, cold, pop_top).toarray()
    cold_counts = targets.groupby("user_id").size().loc[cold].to_numpy()
    np.savez(
        cache / "groups.npz",
        **groups,
        cold=cold.to_numpy(),
        cold_labels=cold_labels,
        cold_counts=cold_counts,
    )
    meta = {
        "dataset_sha256": report["dataset_sha256"],
        "catalog_sha256": baseline.array_digest(catalog),
        "catalog_size": len(catalog),
        "users_in_file": int(events.user_id.nunique()),
        "test_views": len(targets),
        "source_k": SOURCE_K,
        "sources": SOURCES,
        "windows": WINDOWS,
        "training_history_until": WINDOWS[0][0],
        "torch": str(torch.__version__),
        "device": str(device),
        "weights": {
            k: report["artifact_sha256"][k]
            for k in ("sasrec_trained_pt", "two_tower_base_weights", "two_tower_items")
        },
        "train_without_common_history": int(before.user_id.nunique() - len(groups["warm"])),
        "groups": {k: len(v) for k, v in groups.items()},
    }
    (cache / "meta.json").write_text(json.dumps(meta, indent=2))


def load_pool(cache, split):
    folder = cache / str(split)
    return {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}


def pilot_training(path):
    """Для проверки старых весов берём ровно те пары, на которых учились в ноутбуке."""
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["split"] == 0
        users = archive["user_id"][mask]
        items = archive["item_id"][mask]
        pair = pd.MultiIndex.from_arrays([users, items])
        target_mask = archive["target_split"] == 0
        target = pd.MultiIndex.from_arrays(
            [archive[k][target_mask] for k in ("target_user_id", "target_item_id")]
        )
        values = np.column_stack([archive[s][mask] for s in SOURCES])
        flags = np.column_stack([archive["rank_" + s][mask] <= SOURCE_K for s in SOURCES])
        return values, flags, pair.isin(target).astype(np.uint8)


def features(values, flags, mode, edges):
    """PLE и log1p применяются к исходным оценкам независимо друг от друга."""
    width = sum(len(e) - 1 for e in edges) if mode == "ple" else 3
    x = np.empty((len(values), width + 3), dtype=np.float64, order="C")
    for start in range(0, len(x), 200_000):
        stop = start + 200_000
        block = values[start:stop].astype(np.float64)
        if mode == "ple":
            offset = 0
            for j, e in enumerate(edges):
                n = len(e) - 1
                x[start:stop, offset : offset + n] = np.clip(
                    (block[:, j : j + 1] - e[:-1]) / np.diff(e), 0, 1
                )
                offset += n
        else:
            if mode == "log":
                block[:, 0] = np.log1p(block[:, 0])
            x[start:stop, :3] = block
        x[start:stop, -3:] = flags[start:stop]
    return x


def fit_all(cache, training, data, test):
    if training == "pilot":
        values, flags, labels = pilot_training(
            ROOT / "two_tower_dssm/artifacts/kion_ranking_pool.npz"
        )
    else:
        selection = slice(None)
        if training == "active":
            groups = np.load(cache / "groups.npz")
            selection = np.isin(data["users"], groups["active"])[data["row"]]
        values, flags, labels = (data[key][selection] for key in ["scores", "flags", "view"])
    edges = [np.unique(np.quantile(values[:, i], np.linspace(0, 1, 6))) for i in range(3)]
    result = {
        "pairs": len(values),
        "positives": int(labels.sum()),
        "edges": [e.tolist() for e in edges],
    }
    print("Обучение", training, len(values), result["positives"])
    for mode in VARIANTS:
        x = features(values, flags, mode, edges)
        z = features(test["scores"], test["flags"], mode, edges)
        if mode != "raw":
            scaler = StandardScaler(copy=False).fit(x[:, :-3])
            x[:, :-3] = scaler.transform(x[:, :-3])
            z[:, :-3] = scaler.transform(z[:, :-3])
        model = LogisticRegression(solver="newton-cholesky", C=1.0, tol=1e-10, max_iter=100)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, labels)
        scores = model.decision_function(z)
        assert np.isfinite(scores).all() and np.isfinite(model.coef_).all()
        result[mode] = {"steps": int(model.n_iter_[0]), "features": x.shape[1]}
        print(training, mode, result[mode])
        np.save(cache / f"{training}_{mode}.npy", scores)
        del x, z
    (cache / f"{training}.json").write_text(json.dumps(result, indent=2))


def metrics(scores, row, labels, counts):
    """На входе пары упорядочены по пользователю и item_id. У каждого таргета вес 1."""
    assert np.all(counts > 0) and np.isfinite(scores).all()
    order = np.lexsort((-scores, row))
    starts = np.cumsum(np.bincount(row, minlength=len(counts))) - np.bincount(
        row, minlength=len(counts)
    )
    positions = np.arange(len(order)) - starts[row[order]] + 1
    subset = positions <= 10
    idx = order[subset]
    hits = np.bincount(row[idx], weights=labels[idx], minlength=len(counts))
    dcg = np.bincount(
        row[idx],
        weights=labels[idx] / np.log2(1 + positions[subset]),
        minlength=len(counts),
    )
    ideal = np.cumsum(1 / np.log2(np.arange(2, 12)))[np.minimum(counts, 10) - 1]
    result = np.column_stack((hits / counts, dcg / ideal))
    assert np.all((0 <= result) & (result <= 1 + 1e-12))
    return result


def by_position(scores, row, labels, counts):
    """Вклад каждой позиции в макросреднее по пользователям с историей."""
    order = np.lexsort((-scores, row))
    lengths = np.bincount(row, minlength=len(counts))
    assert np.all(lengths >= 10)
    starts = np.cumsum(lengths) - lengths
    hit = labels[order[starts[:, None] + np.arange(10)]]
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal = discounts.cumsum()[np.minimum(counts, 10) - 1]
    return {
        "hits": hit.sum(axis=0).tolist(),
        "recall": (hit / counts[:, None]).mean(axis=0).tolist(),
        "ndcg": (hit * discounts / ideal[:, None]).mean(axis=0).tolist(),
    }


def compare(scores, reference):
    """Парный бутстреп. Повторяющиеся пары разниц можно выбирать по их частотам."""
    delta = (scores - reference) * 100
    values, freq = np.unique(delta, axis=0, return_counts=True)
    n = len(delta)
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, 2))
    for start in range(0, DRAWS, 200):
        size = min(200, DRAWS - start)
        if n < 1000:
            # Для контрольной выборки повторяем последовательность индексов из ноутбука.
            sampled = rng.integers(0, n, size=(size, n))
            draws[start : start + size] = delta[sampled].mean(axis=1)
            continue
        sampled = rng.multinomial(n, freq / n, size=size)
        draws[start : start + size] = sampled @ values / n
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "delta": delta.mean(axis=0).tolist(),
        "low": low.tolist(),
        "high": high.tolist(),
        "up": (delta > 1e-10).sum(axis=0).tolist(),
        "down": (delta < -1e-10).sum(axis=0).tolist(),
    }


def evaluate(cache, output):
    data = load_pool(cache, 1)
    groups = np.load(cache / "groups.npz")
    meta = json.loads((cache / "meta.json").read_text())
    this_sample = ROOT / "two_tower_dssm/artifacts/kion_ranking_pool.npz"
    meta.update(
        sklearn=sklearn.__version__,
        seed=SEED,
        draws=DRAWS,
        C=1,
        tol=1e-10,
        solver="newton-cholesky",
        sample_sha256=baseline.digest(this_sample.read_bytes()),
    )
    users, row, labels, counts = (data[key] for key in ["users", "row", "view", "counts"])
    mask = {name: np.isin(users, groups[name]) for name in ("pilot", "active", "warm", "rolling")}
    assert mask["rolling"].all() and len(np.intersect1d(groups["cold"], users)) == 0
    assert counts.sum() + groups["cold_counts"].sum() == meta["test_views"]
    mask["outside_pilot"] = mask["warm"] & ~mask["pilot"]
    mask["inactive"] = mask["warm"] & ~mask["active"]
    mask["new"] = ~mask["warm"]
    parsed = {}
    in_pool = np.bincount(row, weights=labels, minlength=len(users))
    oracle = metrics(labels.astype(float), row, labels, counts)
    for name, take in mask.items():
        parsed[name] = {
            "users": int(take.sum()),
            "views": int(counts[take].sum()),
            "pool_hits": int(in_pool[take].sum()),
            "potential_users": int((in_pool[take] > 0).sum()),
            "oracle": oracle[take].mean(axis=0).tolist(),
        }
    cold_row = np.repeat(np.arange(len(groups["cold"])), 10)
    cold = metrics(
        np.zeros(len(cold_row)),
        cold_row,
        groups["cold_labels"].ravel(),
        groups["cold_counts"],
    )
    parsed["cold"] = {
        "users": len(cold),
        "views": int(groups["cold_counts"].sum()),
        "popular": cold.mean(axis=0).tolist(),
        "hits": int(groups["cold_labels"].sum()),
    }
    parsed["all"] = {"users": len(users) + len(cold), "views": meta["test_views"]}
    results = {
        "protocol": meta,
        "cohorts": parsed,
        "models": {},
        "metric_order": ["Recall@10", "NDCG@10"],
    }
    for training in ("pilot", "active", "warm"):
        model = json.loads((cache / (training + ".json")).read_text())
        stats = {
            k: metrics(np.load(cache / f"{training}_{k}.npy"), row, labels, counts)
            for k in VARIANTS
        }
        np.savez(cache / f"metrics_{training}.npz", **stats, **mask, cold=cold)
        tests = {}
        for name in [*mask, "all"]:
            if name == "all":
                tested = {k: np.vstack([v, cold]) for k, v in stats.items()}
            else:
                tested = {k: v[mask[name]] for k, v in stats.items()}
            checks = (
                ("raw", "log", "ple")
                if training == "warm" and name in ("warm", "rolling", "all")
                else ("ple",)
            )
            tests[name] = {
                "mean": {k: v.mean(axis=0).tolist() for k, v in tested.items()},
                "vs_std_pp": {k: compare(tested[k], tested["std"]) for k in checks},
            }
            print(
                training,
                name,
                parsed[name]["users"],
                tests[name]["vs_std_pp"]["ple"]["delta"],
            )
        results["models"][training] = {"fit": model, "test": tests}
    positions = {}
    for key in VARIANTS:
        record = by_position(np.load(cache / f"warm_{key}.npy"), row, labels, counts)
        totals = [sum(record[name]) for name in ("recall", "ndcg")]
        assert np.allclose(
            totals,
            results["models"]["warm"]["test"]["rolling"]["mean"][key],
            atol=1e-12,
        )
        positions[key] = record
    results["warm_fit_rolling_test_positions"] = positions
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Новая папка для промежуточных массивов",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "artifacts/kion_full_ranking.json",
    )
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    prepare(args.data, args.cache, torch.device(args.device))
    train, test = load_pool(args.cache, 0), load_pool(args.cache, 1)
    for recipe in ("pilot", "active", "warm"):
        fit_all(args.cache, recipe, train, test)
    evaluate(args.cache, args.output)
