"""Загрузка учебного архива и оформление графиков для семинара SASRec."""

import hashlib
import io
import json
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

NAVY, TEAL, OCHRE = "#24466A", "#087F82", "#B86727"
INK, GRID = "#182B3A", "#CBD5DA"
WEIGHT_MAP = LinearSegmentedColormap.from_list(
    "weights", ["#F2F7F7", "#96C9C6", "#297E80", "#064E55"]
)
WEIGHT_MAP.set_bad("#E0E5E8")


def plot_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#A1AFB8",
            "axes.titleweight": "semibold",
            "axes.titlepad": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=[NAVY, TEAL, OCHRE, "#775788"]),
            "figure.dpi": 120,
            "savefig.dpi": 160,
        }
    )


def load_archive(path, stages, device):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["schema_version"] == 2:
            assert manifest["initial_step"] == 0
            assert len(manifest["initial_parameters_sha256"]) == 64
        elif manifest["schema_version"] == 1:
            print("В этом старом архиве случайная сеть сохранена до повторной инициализации.")
            print("Для сравнения одной сети до первого шага и после обучения откройте новый ZIP.")
        else:
            raise ValueError(f"Неизвестная версия формата архива: {manifest['schema_version']}")
        for name, checksum in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == checksum, name
        catalog = (
            pd.read_csv(archive.open("catalog.csv")).sort_values("code").reset_index(drop=True)
        )
        histories = json.loads(archive.read("histories.json"))
        embeddings = {
            label: np.load(io.BytesIO(archive.read(f"embeddings_{stage}.npy")), allow_pickle=False)
            for label, stage in stages.items()
        }
        models = {
            label: torch.jit.load(
                io.BytesIO(archive.read(f"{stage}.pt")), map_location=device
            ).eval()
            for label, stage in stages.items()
        }

    assert catalog.item_id.is_unique and len(catalog) == manifest["vocab_size"]
    assert manifest["embedding_dim"] == 32 and manifest["history_length"] == 100
    for stage, model in models.items():
        torch.testing.assert_close(torch.from_numpy(embeddings[stage]), model.items[1:].cpu())
    assert np.array_equal(catalog.code, np.arange(1, len(catalog) + 1))
    assert all(matrix.shape == (len(catalog), 32) for matrix in embeddings.values())
    assert all(np.isfinite(matrix).all() for matrix in embeddings.values())
    assert not np.array_equal(*embeddings.values())
    return manifest, catalog, histories, embeddings, models


def plot_attention(raw, weights, future):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4), layout="constrained", sharey=True)
    cmap = WEIGHT_MAP.copy()
    cmap.set_bad("#E8EAED")
    weights_without_mask = raw.softmax(dim=-1).numpy()
    weights_with_mask = np.ma.masked_where(future.numpy(), weights.numpy())

    for ax, title, values in zip(
        axes,
        ("Без маски", "С каузальной маской"),
        (weights_without_mask, weights_with_mask),
    ):
        image = ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=["A", "B", "C"],
            yticklabels=["После A", "После B", "После C"],
            xlabel="Просмотр, из которого берём значение",
            title=title,
        )
        for row, col in np.ndindex(weights.shape):
            blocked = np.ma.is_masked(values[row, col])
            value = 0 if blocked else float(values[row, col])
            label = "0 · закрыт" if blocked else f"{value:.2f}".replace(".", ",")
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                color="white" if value > 0.55 else INK,
            )
    axes[0].set_ylabel("Позиция запроса")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Вес после softmax")
    fig.suptitle("Одна история, два способа посчитать веса")
    plt.show()


def plot_pca(centered, pca, labels, genre_aliases, colors):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, (stage, matrix) in zip(axes, centered.items()):
        xy = pca.transform(matrix)
        for (genre, color), marker in zip(colors.items(), ["o", "^", "s", "D"]):
            present = labels == genre
            ax.scatter(
                xy[present, 0],
                xy[present, 1],
                s=25,
                alpha=0.70,
                color=color,
                marker=marker,
                linewidths=0,
                label=genre,
            )
        ax.set(title=stage, xlabel="Общая компонента 1")
    axes[0].set_ylabel("Общая компонента 2")
    fig.suptitle("Те же фильмы на общих осях PCA")
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    plt.show()


def plot_overlap(outcomes):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True, sharey=True)
    for ax, (stage, rows) in zip(axes, outcomes.groupby("Модель", sort=False)):
        ax.hist(
            rows["Разница"],
            bins=np.arange(-1.025, 1.07, 0.05),
            color=NAVY if stage == "SASRec до обучения" else TEAL,
            edgecolor="white",
        )
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(rows["Разница"].mean(), color=OCHRE, linestyle="--", label="Средняя разница")
        ax.set(title=stage, xlabel="Общий конец минус разные концы", xlim=(-1.05, 1.05))
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Число пар")
    fig.suptitle("Как изменилась доля общих фильмов в топ-10")
    fig.tight_layout()
    plt.show()


def score_inputs(model, sequences):
    batch = torch.zeros((len(sequences), 100), dtype=torch.long, device=model.items.device)
    for row, sequence in enumerate(sequences):
        recent = sequence[-batch.shape[1] :]
        if len(recent) == 0:
            raise ValueError("Для прогноза SASRec нужен хотя бы один просмотр.")
        batch[row, -len(recent) :] = torch.as_tensor(recent, device=batch.device)
    with torch.no_grad():
        hidden, scores = model(batch)
    return hidden, scores


def score_pairs(model, pair_batch, prefix_length=7):
    sequences = []
    blocked = []
    for a, b, x, y in pair_batch:
        left, right = a[-prefix_length:], b[-prefix_length:]
        sequences.extend([left + [x], left + [y], right + [x], right + [y]])
        blocked.append(sorted(set(a + b + [x, y])))
    hidden, scores = score_inputs(model, sequences)
    for index, seen in enumerate(blocked):
        # Во входе модели код 0 занят PAD. В матрице scores столбец 0 соответствует коду 1.
        columns = torch.tensor(seen, device=model.items.device) - 1
        scores[4 * index : 4 * index + 4, columns] = -torch.inf
    tens = (scores.topk(10).indices + 1).cpu().numpy().reshape(-1, 4, 10)
    states = hidden[:, -1].cpu().numpy().reshape(len(pair_batch), 4, -1)
    return tens, states


def overlap(left, right):
    return len(set(left) & set(right)) / 10


def compare_pairs(models, pairs):
    rankings = {}
    comparisons = []
    same_ending_checks = []
    for stage, model in models.items():
        batches = [
            score_pairs(model, pairs[start : start + 8]) for start in range(0, len(pairs), 8)
        ]
        lists = np.concatenate([tens for tens, states in batches])
        states = np.concatenate([states for tens, states in batches])
        rankings[stage] = lists
        # В каждой четвёрке сравниваем P+x с Q+x, затем P+y с Q+y.
        first, second = states[:, :2], states[:, 2:]
        relative_change = np.linalg.norm(first - second, axis=-1) / np.linalg.norm(first, axis=-1)
        same_order = (lists[:, :2] == lists[:, 2:]).all(axis=-1)
        same_ending_checks.append(
            {
                "Модель": stage,
                "Сравнений": same_order.size,
                "Совпал порядок всех 10": int(same_order.sum()),
                "Мин. изменение h, %": 100 * relative_change.min(),
                "Макс. изменение h, %": 100 * relative_change.max(),
            }
        )
        for index, (ax, ay, bx, by) in enumerate(lists):
            same = (overlap(ax, bx) + overlap(ay, by)) / 2
            different = (overlap(ax, by) + overlap(ay, bx)) / 2
            comparisons.append([stage, index, same, different, round(same - different, 4)])
    outcomes = pd.DataFrame(
        comparisons,
        columns=["Модель", "Пара", "Общий конец", "Разные концы", "Разница"],
    )
    return rankings, outcomes, same_ending_checks
