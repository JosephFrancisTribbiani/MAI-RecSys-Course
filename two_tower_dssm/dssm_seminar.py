"""Загрузка архивов KION, проверки и рисунки для seminar.ipynb."""

import hashlib
import io
import json
import warnings
from html import escape
from pathlib import Path
from textwrap import fill
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

NAVY, TEAL, OCHRE = "#24466A", "#087F82", "#B86727"
INK, GRID = "#182B3A", "#CBD5DA"


def present_table(frame, *, reveal=None, note=None):
    """Показываем таблицу в ноутбуке. Если задан заголовок, ответ раскрывается по нажатию."""
    from IPython.display import display

    html = frame.to_html(border=0, escape=True, classes="kion-table")
    html = html.replace(
        "<table ",
        '<table style="font-size:15px;line-height:1.35;font-variant-numeric:tabular-nums" ',
    )
    plain = frame.to_string()
    if note:
        html += f"<p>{escape(note)}</p>"
        plain += "\n" + note
    if reveal:
        html = (
            '<details><summary style="cursor:pointer;font-size:16px;font-weight:600;'
            'padding:8px 12px;border-left:4px solid #087f82;background:#0a908015">'
            f"{escape(reveal)}</summary>{html}</details>"
        )
    display({"text/plain": plain, "text/html": html}, raw=True)


def show_pool_examples(frame):
    """Рядом с названием показываем флаги, затем отдельно оценки и места в каталоге."""
    sources = ["popular", "sasrec", "dssm"]
    names = ["Popular", "SASRec", "Башни"]
    named = frame.set_index("title", append=True).rename_axis(["ID", "Фильм"])
    for prefix, label in [
        ("from_", None),
        ("", "Сравнить оценки трёх моделей"),
        ("rank_", "Посмотреть места в полном каталоге"),
    ]:
        table = named[[prefix + s for s in sources]].copy()
        table.columns = names
        present_table(table, reveal=label)


def show_group_effect(groups):
    """В основной таблице оставляем вклады и разницы, размеры групп доступны отдельно."""
    frame = format_group_summary(groups).rename_axis("Пользователей")
    display_names = {
        "Без logQ, 3 эпохи": "Без logQ · 3",
        "С logQ, 3 эпохи": "logQ · 3",
        "С logQ, 6 эпох": "logQ · 6",
        "Прибавка от logQ": "Эффект logQ",
        "Прибавка от 3 до 6 эпох": "Ещё 3 эпохи",
    }
    present_table(frame[[c for c in display_names if c in frame]].rename(columns=display_names))
    present_table(frame[["Фильмов в каталоге", "Таргетов недели"]], reveal="Размеры групп")


def show_rare_results(rare_table):
    """Сначала сравниваем фильмы, позиции и попадания, затем доли с разными знаменателями."""
    columns = ["Разных фильмов", "Мест в сотнях", "Попаданий"]
    present_table(rare_table[columns].rename(columns={"Мест в сотнях": "Мест в top-100"}))
    present_table(rare_table.drop(columns=columns), reveal="Покрытие и вклад в Recall@100")


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#A1AFB8",
            "axes.titleweight": "bold",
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


WEIGHT_MAP = LinearSegmentedColormap.from_list(
    "weights", ["#F2F7F7", "#96C9C6", "#297E80", "#064E55"]
)
WEIGHT_MAP.set_bad("#E0E5E8")


def select_device(requested):
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Выбран режим CUDA, но PyTorch не видит GPU.")
    return device


def plot_toy_scores(movies, titles, stories, scores):
    fig, (plane, matrix) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for (x, y), name in zip(movies.cpu().tolist(), titles):
        plane.arrow(
            0, 0, x, y, width=0.009, head_width=0.045, length_includes_head=True, color=TEAL
        )
        plane.annotate(name, (x, y), xytext=(3, 5), textcoords="offset points")
    plane.set(
        xlim=(-0.12, 1.4),
        ylim=(-0.12, 1.18),
        aspect="equal",
        xlabel="Координата 1",
        ylabel="Координата 2",
        title="Векторы трёх фильмов",
    )
    matrix.imshow(scores.cpu(), cmap=WEIGHT_MAP, vmin=0, vmax=1)
    matrix.set(
        xticks=range(3),
        xticklabels=titles,
        yticks=range(3),
        yticklabels=stories,
        title="Оценка пары q · v",
        xlabel="Кандидат  ·  рамка отмечает таргет",
    )
    for i in range(3):
        for j in range(3):
            matrix.text(
                j,
                i,
                f"{scores[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if scores[i, j] > 0.55 else "black",
            )
    for i in range(len(stories)):
        matrix.add_patch(
            plt.Rectangle(
                (i - 0.44, i - 0.44), 0.88, 0.88, fill=False, edgecolor="white", linewidth=1.8
            )
        )
    plt.show()


def first_row(query, movies, titles, target_columns):
    unit_query = torch.nn.functional.normalize(query, dim=1)
    scores_row = unit_query @ movies.T
    logits = scores_row / 0.2
    loss = torch.nn.functional.cross_entropy(logits, target_columns[:1])
    return loss, {
        "q₁": unit_query[0, 0].item(),
        "q₂": unit_query[0, 1].item(),
        **dict(zip(titles, scores_row[0].detach().cpu().tolist())),
        "Доля таргета": logits.softmax(dim=1)[0, 0].item(),
        "Лосс": loss.item(),
    }


def logq_columns(titles, p_train, q_in_batch, logits, logits_logq):
    return pd.DataFrame(
        {
            "p по журналу": p_train.tolist(),
            "Q при трёх строках": q_in_batch.tolist(),
            "−ln Q": (-q_in_batch.log()).tolist(),
            "Логит U₁": logits[0].tolist(),
            "Логит U₁ с logQ": logits_logq[0].tolist(),
        },
        index=titles,
    ).round(3)


def logq_rows(stories, titles, target_columns, losses, losses_logq):
    return pd.DataFrame(
        {
            "Таргет": [titles[j] for j in target_columns.tolist()],
            "Доля таргета": (-losses).exp().tolist(),
            "Доля таргета с logQ": (-losses_logq).exp().tolist(),
            "Лосс": losses.tolist(),
            "Лосс с logQ": losses_logq.tolist(),
        },
        index=stories,
    )


def load_towers(artifact, device):
    with ZipFile(artifact) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
        catalog = pd.read_csv(z.open("catalog.csv")).set_index("code")
        examples = json.loads(z.read("examples.json"))
        cold_items = json.loads(z.read("cold_items.json"))
        genres = np.load(io.BytesIO(z.read("genre_features.npy")), allow_pickle=False)
        item_vec, query_vec, weights = {}, {}, {}
        for stage in ["initial", "trained"]:
            item_vec[stage] = np.load(
                io.BytesIO(z.read(f"item_vectors_{stage}.npy")), allow_pickle=False
            )
            query_vec[stage] = np.load(
                io.BytesIO(z.read(f"query_vectors_{stage}.npy")), allow_pickle=False
            )
            with np.load(io.BytesIO(z.read(f"weights_{stage}.npz")), allow_pickle=False) as arrays:
                weights[stage] = {
                    key: torch.as_tensor(arrays[key], device=device) for key in arrays
                }
    assert catalog.index.tolist() == list(range(1, len(catalog) + 1))
    assert len(examples) == len(query_vec["trained"])
    return manifest, catalog, examples, cold_items, genres, item_vec, query_vec, weights


def transition_table(pairs, cards):
    """Подставляем названия из каталога, сохраняя порядок строк и дубли."""
    return pd.DataFrame(
        {
            "Дата просмотра": pairs.history_date,
            "История": pairs.history_id.map(cards.title),
            "Дата таргета": pairs.target_date,
            "Таргет": pairs.target_id.map(cards.title),
        }
    ).set_axis(pd.RangeIndex(1, len(pairs) + 1, name="Строка"))


def load_variants(artifact, manifest):
    """Сверяем набор данных и исходные векторы перед сравнением архитектур."""
    path = artifact.with_name("dssm_variants.json")
    variants = json.loads(path.read_text(encoding="utf-8"))
    assert variants["dataset_sha256"] == manifest["dataset_sha256"]
    assert variants["base_item_vectors_sha256"] == manifest["sha256"]["item_vectors_trained.npy"]
    return variants


def project(inputs, params, prefix):
    hidden = torch.nn.functional.linear(
        inputs, params[f"{prefix}.0.weight"], params[f"{prefix}.0.bias"]
    ).relu()
    output = torch.nn.functional.linear(
        hidden, params[f"{prefix}.2.weight"], params[f"{prefix}.2.bias"]
    )
    return torch.nn.functional.normalize(output, dim=-1)


def encode_query(histories, params, length):
    device = params["history_id.weight"].device
    histories = [h[-length:] for h in histories]
    n_items = params["history_id.weight"].shape[0] - 1
    if not histories or any(len(h) == 0 or min(h) < 1 or max(h) > n_items for h in histories):
        raise ValueError("Для каждой истории укажите хотя бы один положительный код из каталога.")
    # Код 0 заполняет пустые позиции. Делим на число реальных событий в выбранном окне.
    padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(h, dtype=torch.long, device=device) for h in histories], batch_first=True
    )
    mask = (padded != 0).unsqueeze(-1)
    pooled = (params["history_id.weight"][padded] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return project(pooled, params, "query_mlp")


def encode_items(ids, features, params):
    device = params["item_id.weight"].device
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    features = torch.as_tensor(features, dtype=torch.float32, device=device)
    inputs = torch.cat([params["item_id.weight"][ids], features], dim=1)
    return project(inputs, params, "item_mlp")


def plot_score_components(q, v, products):
    fig, (vec_ax, score_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(9, 4.4),
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.65]},
    )
    pair_vectors = np.vstack([q, v])
    bound = np.abs(pair_vectors).max()
    im = vec_ax.imshow(
        pair_vectors,
        aspect="auto",
        cmap="BrBG",
        vmin=-bound,
        vmax=bound,
        extent=[0.5, len(q) + 0.5, 1.5, -0.5],
    )
    vec_ax.set(yticks=[0, 1], yticklabels=["История  q", "Фильм  v"], title="1. Выходы двух башен")
    fig.colorbar(im, ax=[vec_ax, score_ax], label="Значение q или v", shrink=0.55)
    score_ax.bar(np.arange(1, len(q) + 1), products, color=np.where(products >= 0, TEAL, OCHRE))
    score_ax.axhline(0, color=INK, linewidth=0.8)
    score_ax.set(
        xticks=[1, 8, 16, 24, len(q)],
        xlabel="Координата",
        ylabel="Произведение",
        title=f"2. Вклад каждой координаты · сумма = {products.sum():.3f}",
    )
    plt.show()


def plot_attention(attention, catalog, event_codes):
    n_shown = min(7, len(attention))
    chosen = np.argsort(-attention, kind="stable")[:n_shown][::-1]
    event_labels = [f"{i + 1}. {str(catalog.at[event_codes[i], 'title'])[:38]}" for i in chosen]
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    ax.hlines(range(n_shown), 0, attention[chosen], color=GRID, linewidth=1.5)
    ax.scatter(attention[chosen], range(n_shown), color=TEAL, s=52, label="Обучаемый вес")
    ax.axvline(1 / len(event_codes), color=OCHRE, linestyle="--", label="Вес при среднем")
    ax.set(
        yticks=range(n_shown),
        yticklabels=event_labels,
        xlabel="Доля в сумме по всей истории",
        title=f"Самые большие веса: {n_shown} из {len(attention)} просмотров",
        xlim=(0, None),
    )
    ax.legend(loc="lower right")
    plt.show()


def top_codes(scores, pool, seen, k=10):
    # scores и pool относятся к одним и тем же фильмам.
    keep = ~np.isin(pool, seen)
    allowed, values = pool[keep], scores[keep]
    order = np.lexsort((allowed, -values))
    return allowed[order[:k]]


def retrieve(item_vectors, user_vector, seen, codes):
    scores = np.einsum("ij,j->i", item_vectors, user_vector)
    return top_codes(scores, codes, seen)


def query_for(history, params, history_length):
    return encode_query([history], params, history_length)[0].cpu().numpy()


def titles_for(found, catalog):
    return catalog.loc[found, "title"].astype(str).to_list()


def load_logq(logq_path, manifest, device):
    with np.load(logq_path, allow_pickle=False) as arrays:
        logq_meta = json.loads(arrays["manifest"].item())
        assert logq_meta["dataset_sha256"] == manifest["dataset_sha256"]
        assert logq_meta["base_weights_sha256"] == manifest["sha256"]["weights_trained.npz"]
        params_logq = {
            k: torch.as_tensor(arrays[k], device=device)
            for k in arrays
            if k.startswith(("history_id.", "query_mlp."))
        }
        vectors_logq = arrays["item_vectors"]
    return logq_meta, params_logq, vectors_logq


def ranking_titles(rankings, catalog, seen):
    """Проверяем фильтр просмотренного и подставляем названия по кодам фильмов."""
    for found in rankings.values():
        assert not set(found) & set(seen)
    return pd.DataFrame(
        {name: titles_for(found, catalog) for name, found in rankings.items()}, index=range(1, 11)
    )


def check_history_window(examples, codes, params, history_length):
    """Более ранний просмотр за пределами окна не должен влиять на вектор."""
    history = next(e["history"] for e in examples if len(e["history"]) == history_length)
    with_extra, cropped = encode_query([[int(codes[0])] + history, history], params, history_length)
    torch.testing.assert_close(with_extra, cropped)


def compare_updated_history(
    models, history, updated_history, seen, updated_seen, codes, catalog, history_length
):
    lists_to_show = {}
    overlap_after_watch = {}
    for label, params, items in models:
        before = retrieve(items, query_for(history, params, history_length), seen, codes)
        after = retrieve(
            items, query_for(updated_history, params, history_length), updated_seen, codes
        )
        assert not set(after).intersection(updated_seen)
        lists_to_show[f"{label} · до"] = titles_for(before, catalog)
        lists_to_show[f"{label} · после"] = titles_for(after, catalog)
        overlap_after_watch[label] = len(set(before).intersection(after))
    return lists_to_show, overlap_after_watch


def show_after_watch(
    watched, history, seen, codes, catalog, length, base, base_vec, logq, logq_vec
):
    """Для одного добавленного просмотра сравниваем списки и число общих позиций."""
    from IPython.display import display

    models = [("Обычное обучение", base, base_vec), ("С logQ", logq, logq_vec)]
    updated_seen = sorted(set(seen).union([watched]))
    titles, overlap = compare_updated_history(
        models, history, history + [watched], seen, updated_seen, codes, catalog, length
    )
    display(pd.DataFrame(titles, index=np.arange(1, 11)).rename_axis("Позиция"))
    print("Сколько фильмов сохранилось в top-10 после просмотра:")
    display(pd.Series(overlap, name="Общих фильмов").to_frame())


def find_comparison(artifact):
    """Ищем общую таблицу бейзлайнов в репозитории или рядом с выгрузкой для Colab."""
    paths = (
        Path("../candidate_baselines/kion_comparison.json"),
        artifact.with_name("kion_comparison.json"),
        Path("kion_comparison.json"),
    )
    return next((p for p in paths if p.is_file()), None)


def comparison_table(measured):
    """Доли показываем в процентах, число фильмов оставляем в штуках."""
    cols = ["Recall@10", "Recall@100", "Coverage@10", "Coverage@100"]
    table = measured[cols].mul(100)
    table.columns = ["Recall@10, %", "Recall@100, %", "Покрытие@10, %", "Покрытие@100, %"]
    table["Фильмов при K=10"] = measured["distinct_items"]
    table["Фильмов при K=100"] = measured["distinct_items@100"]
    return table.rename_axis("Способ выдачи").round(2)


def load_comparison(report_path, manifest, logq_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version", 1) < 2:
        raise ValueError(
            "Для сравнения при K = 100 загрузите текущий kion_comparison.json из курса."
        )
    labels = {
        "random": "Случайная выдача",
        "popular": "По популярности",
        "ials": "Implicit ALS",
        "ease": "EASE",
        "sasrec": "SASRec",
        "mean_hybrid": "Две башни без logQ · 3 эпохи",
        "mean_hybrid_logq": "Две башни с logQ · 3 эпохи",
        "mean_hybrid_logq6": "Две башни с logQ · 6 эпох",
        "mean_genres": "Две башни, только жанры фильма",
        "attention_hybrid": "Две башни, взвешенная история",
    }
    measured = pd.DataFrame(report["results"]).set_index("model")
    if "mean_hybrid_logq6" not in measured.index:
        print("Для строки с шестью эпохами загрузите обновлённый kion_comparison.json.")
        del labels["mean_hybrid_logq6"]
    measured = measured.loc[list(labels)].rename(index=labels)
    same_run = (
        report["dataset_sha256"] == manifest["dataset_sha256"]
        and report["artifact_sha256"]["two_tower_items"]
        == manifest["sha256"]["item_vectors_trained.npy"]
        and report["artifact_sha256"]["two_tower_base_weights"]
        == manifest["sha256"]["weights_trained.npz"]
    )
    if logq_path.is_file():
        same_run &= (
            report["artifact_sha256"]["two_tower_logq_inference"]
            == hashlib.sha256(logq_path.read_bytes()).hexdigest()
        )
    if not same_run:
        print("Таблица показывает сохранённый прогон курса. Ваш датасет или веса отличаются.")
    return report, measured


def plot_recall_coverage(measured):
    # Круг — первые 10, ромб — первые 100 позиций одной выдачи.
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.7), layout="constrained")
    y = np.arange(len(measured))
    for ax, metric, title in zip(
        axes, ["Recall", "Coverage"], ["Средний Recall пользователя", "Доля каталога в выдачах"]
    ):
        ten = 100 * measured[f"{metric}@10"]
        hundred = 100 * measured[f"{metric}@100"]
        ax.hlines(y, ten, hundred, color="#9dabae", linewidth=1.6)
        ax.scatter(
            ten,
            y,
            marker="o",
            s=42,
            facecolor="white",
            edgecolor=NAVY,
            linewidth=1.8,
            label="K = 10",
            zorder=3,
        )
        ax.scatter(hundred, y, marker="D", s=23, color=TEAL, label="K = 100", zorder=4)
        ax.set(
            title=title,
            xlabel="%",
            xlim=(-2, 102 if metric == "Coverage" else np.ceil(hundred.max() / 10) * 10 + 2),
        )
        ax.grid(axis="x", alpha=0.18)
    axes[0].set_yticks(y, labels=measured.index)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    plt.show()


def load_popularity(popularity_path, report):
    with np.load(popularity_path, allow_pickle=False) as data:
        pop_meta = json.loads(data["manifest"].item())
        pop_films = pd.DataFrame({key: data[key] for key in data.files if key != "manifest"})
    pop_protocol = pop_meta["protocol"]
    assert pop_meta["k"] == 100
    if report is not None:
        assert (
            pop_protocol == report["protocol"]
            and pop_meta["artifact_sha256"] == report["artifact_sha256"]
        )
    n_users = pop_protocol["users"]
    n_slots = n_users * pop_meta["k"]
    pop_films = pop_films.rename(
        columns=lambda name: (
            name.replace("mean_hybrid_logq6_", "logq6_")
            .replace("mean_hybrid_logq_", "logq_")
            .replace("mean_hybrid_", "base_")
        )
    )
    # У фильма вне общего каталога могут быть таргеты недели и ноль мест в выдаче.
    assert pop_films["in_catalog"].sum() == pop_protocol["candidates"]
    assert pop_films["weekly_targets"].sum() == pop_protocol["targets"]
    slot_columns = pop_films.filter(regex="_slots$").columns
    assert (pop_films.loc[~pop_films["in_catalog"], slot_columns] == 0).all().all()
    assert (pop_films[slot_columns].sum() == n_slots).all()
    if report is not None:
        results = {r["model"]: r for r in report["results"]}
        for key, model in [("logq6", "mean_hybrid_logq6"), ("ease", "ease"), ("sasrec", "sasrec")]:
            if f"{key}_slots" in pop_films:
                row = results[model]
                np.testing.assert_allclose(
                    pop_films[f"{key}_hit_credit"].sum() / n_users, row["Recall@100"]
                )
                assert (pop_films[f"{key}_slots"] > 0).sum() == row["distinct_items@100"]
    return pop_films, n_users, n_slots


def number(x):
    return f"{int(x):,}".replace(",", " ")


def group_popularity(pop_films, edges, n_users, n_slots, report):
    labels = [
        f"{number(lo)}–{number(hi - 1)}" if np.isfinite(hi) else f"от {number(lo)}"
        for lo, hi in zip(edges, edges[1:])
    ]
    pop_films["group"] = pd.cut(pop_films["train_users"], edges, right=False, labels=labels)
    assert pop_films["group"].notna().all()
    for model_key in ("base", "logq"):
        pop_films[f"{model_key}_reached"] = pop_films[f"{model_key}_slots"] > 0
    pop_films["left"] = pop_films["base_reached"] & ~pop_films["logq_reached"]
    pop_films["entered"] = ~pop_films["base_reached"] & pop_films["logq_reached"]
    grouped = pop_films.groupby("group", observed=False)
    pop_groups = grouped[
        [
            "in_catalog",
            "weekly_targets",
            "base_slots",
            "logq_slots",
            "base_hits",
            "logq_hits",
            "base_hit_credit",
            "logq_hit_credit",
            "base_reached",
            "logq_reached",
            "left",
            "entered",
        ]
    ].sum()
    pop_groups.index.name = "Пользователей фильма в train"
    for model_key in ("base", "logq"):
        pop_groups[f"{model_key}_pp"] = 100 * pop_groups[f"{model_key}_hit_credit"] / n_users
        pop_groups[f"{model_key}_slot_pct"] = 100 * pop_groups[f"{model_key}_slots"] / n_slots
        pop_groups[f"{model_key}_coverage_pct"] = (
            100 * pop_groups[f"{model_key}_reached"] / pop_groups["in_catalog"].replace(0, np.nan)
        )
        assert pop_groups[f"{model_key}_slots"].sum() == n_slots
    pop_groups["delta_pp"] = pop_groups["logq_pp"] - pop_groups["base_pp"]
    if "logq6_hit_credit" in pop_films:
        pop_groups["logq6_pp"] = 100 * grouped["logq6_hit_credit"].sum() / n_users
        pop_groups["epochs_delta_pp"] = pop_groups["logq6_pp"] - pop_groups["logq_pp"]
    if report is not None:
        overall = {r["model"]: r for r in report["results"]}
        for short, key in [("base", "mean_hybrid"), ("logq", "mean_hybrid_logq")]:
            np.testing.assert_allclose(
                pop_groups[f"{short}_pp"].sum(), 100 * overall[key]["Recall@100"]
            )
            assert pop_groups[f"{short}_reached"].sum() == overall[key]["distinct_items@100"]
    return pop_groups


def format_group_summary(pop_groups):
    labels = {
        "in_catalog": "Фильмов в каталоге",
        "weekly_targets": "Таргетов недели",
        "base_pp": "Без logQ, 3 эпохи",
        "logq_pp": "С logQ, 3 эпохи",
        "logq6_pp": "С logQ, 6 эпох",
        "delta_pp": "Прибавка от logQ",
        "epochs_delta_pp": "Прибавка от 3 до 6 эпох",
    }
    columns = [key for key in labels if key in pop_groups]
    return pop_groups[columns].rename(columns=labels).round(3)


def plot_popularity(pop_groups):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True, layout="constrained")
    y = np.arange(len(pop_groups))
    delta = pop_groups["delta_pp"].to_numpy()
    axes[0].barh(y, delta, height=0.51, color=np.where(delta >= 0, TEAL, OCHRE))
    axes[0].axvline(0, color="#536570", linewidth=0.9)
    pad = max(0.5, np.max(np.abs(delta)) * 0.27)
    axes[0].set(
        xlim=(min(0, delta.min()) - pad, max(0, delta.max()) + pad),
        title="Изменение Recall@100",
        xlabel="Вклад группы, п. п.",
    )
    for row, value in zip(y, delta):
        axes[0].annotate(
            f"{value:+.3f}".replace(".", ","),
            (value, row),
            xytext=(3 if value >= 0 else -3, 0),
            textcoords="offset points",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=9,
        )
    for ax, metric, title, xlabel in zip(
        axes[1:],
        ["slot_pct", "coverage_pct"],
        ["Доля мест в top-100", "Покрытие группы"],
        ["% всех мест в top-100", "% доступных фильмов группы"],
    ):
        ax.barh(y - 0.16, pop_groups[f"base_{metric}"], height=0.28, color=NAVY, label="Без logQ")
        ax.barh(y + 0.16, pop_groups[f"logq_{metric}"], height=0.28, color=TEAL, label="С logQ")
        ax.set(title=title, xlabel=xlabel, xlim=(0, 100))
    axes[0].set_yticks(y, labels=pop_groups.index.astype(str))
    axes[0].set_ylabel("Пользователей на фильм")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.18)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    plt.show()


def examples_by_popularity(pop_films, pop_groups, n_users, catalog):
    # Три наибольших вклада в прирост Recall и один пример из самой редкой группы.
    inspect_films = pop_films.loc[pop_films["in_catalog"]].copy()
    inspect_films["delta_pp"] = (
        100 * (inspect_films["logq_hit_credit"] - inspect_films["base_hit_credit"]) / n_users
    )
    inspect_films["slot_change"] = inspect_films["logq_slots"] - inspect_films["base_slots"]
    most_gain = inspect_films.nlargest(3, "delta_pp")
    rare = inspect_films[inspect_films["group"] == pop_groups.index[0]]
    examples_by_pop = pd.concat([most_gain, rare.nsmallest(1, "slot_change")]).drop_duplicates(
        "item_id"
    )
    titles_by_id = catalog.set_index("item_id")["title"]
    examples_by_pop["Фильм в KION"] = examples_by_pop["item_id"].map(titles_by_id)
    return (
        examples_by_pop.set_index("Фильм в KION")[
            ["train_users", "base_slots", "logq_slots", "base_hits", "logq_hits", "delta_pp"]
        ]
        .rename(
            columns={
                "train_users": "Пользователей в train",
                "base_slots": "Мест без logQ",
                "logq_slots": "Мест с logQ",
                "base_hits": "Попаданий без logQ",
                "logq_hits": "Попаданий с logQ",
                "delta_pp": "Разница, п. п.",
            }
        )
        .round(4)
    )


def rare_group_summary(pop_films, n_users):
    rare = pop_films.loc[pop_films["train_users"].between(1, 9)]
    available = int(rare["in_catalog"].sum())
    targets = int(rare["weekly_targets"].sum())
    print(
        f"Редких фильмов в общем каталоге — {number(available)}. "
        f"Пар «пользователь — редкий фильм» за неделю — {number(targets)}."
    )
    rows = []
    missing = []
    for key, label in [
        ("base", "Башни без logQ · 3 эпохи"),
        ("logq", "Башни с logQ · 3 эпохи"),
        ("logq6", "Башни с logQ · 6 эпох"),
        ("ease", "EASE"),
        ("sasrec", "SASRec"),
    ]:
        if f"{key}_slots" not in rare:
            missing.append(label)
            continue
        slots = rare[f"{key}_slots"]
        hits = rare[f"{key}_hits"].sum()
        reached = (slots > 0).sum()
        rows.append(
            {
                "Модель": label,
                "Разных фильмов": reached,
                "Покрытие группы, %": 100 * reached / available,
                "Мест в сотнях": slots.sum(),
                "Попаданий": hits,
                "Найдено таргетов группы, %": 100 * hits / targets,
                "Вклад в Recall@100, п. п.": 100 * rare[f"{key}_hit_credit"].sum() / n_users,
            }
        )
    if missing:
        print(
            "Обновите kion_popularity_at_100.npz, чтобы добавить в таблицу "
            + ", ".join(missing)
            + "."
        )
    return (
        pd.DataFrame(rows)
        .set_index("Модель")
        .round(
            {
                "Покрытие группы, %": 2,
                "Найдено таргетов группы, %": 2,
                "Вклад в Recall@100, п. п.": 6,
            }
        )
    )


def popularity_logits(models, catalog, pop_films, histories, tau, history_length):
    common_ids = pop_films.loc[pop_films["in_catalog"], "item_id"]
    common_mask = catalog["item_id"].isin(common_ids).to_numpy()
    common_rows = np.flatnonzero(common_mask)
    counts = catalog["train_count"].to_numpy()
    assert len(common_rows) == len(common_ids) and np.all(counts > 0)

    log_frequency = np.log(counts[common_mask] / counts.sum())
    plot_data = pd.DataFrame({"log_frequency": log_frequency})
    tail = counts[common_mask] < 10
    diagnostics = []
    for label, params, items in models:
        # Каждый запрос уже единичной длины. Усредняем их без повторной нормировки:
        # среднее скалярных произведений равно произведению на средний запрос.
        with torch.inference_mode():
            queries_by_user = encode_query(histories, params, history_length)
            unit_items = torch.as_tensor(items[common_rows], device=queries_by_user.device)
            assert torch.allclose(
                unit_items.norm(dim=1), torch.ones_like(unit_items[:, 0]), atol=2e-5
            )
            mean_logits = (unit_items @ queries_by_user.mean(dim=0) / tau).cpu().numpy()
        plot_data[label] = mean_logits
        diagnostics.append(
            {
                "Башни": label,
                "Корреляция с логарифмом частоты": np.corrcoef(log_frequency, mean_logits)[0, 1],
                "Средний логит, 1–9 пользователей": mean_logits[tail].mean(),
            }
        )
    return plot_data, pd.DataFrame(diagnostics).set_index("Башни")


def plot_popularity_logits(plot_data):
    bins = pd.cut(plot_data["log_frequency"], bins=14)
    points = plot_data.groupby(bins, observed=True).mean()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for label, marker, style in [("Без logQ", "o", "--"), ("С logQ", "D", "-")]:
        ax.plot(
            points["log_frequency"],
            points[label],
            linestyle=style,
            marker=marker,
            markersize=4,
            label=label,
        )
    ax.axhline(0, color=INK, linewidth=0.7, alpha=0.5)
    ax.set(
        title="Как башни оценивают редкие и популярные фильмы",
        xlabel="Логарифм доли фильма в просмотрах до 16 августа",
        ylabel="Средний логит (косинус / 0,1)",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    plt.show()


def load_ranking_pool(ranking_file, manifest):
    if not ranking_file.is_file():
        raise FileNotFoundError(
            f"Загрузите kion_ranking_pool.npz из материалов курса в {ranking_file.parent}"
        )

    keys = ["split", "user_id", "item_id"]
    with np.load(ranking_file, allow_pickle=False) as data:
        pool_meta = json.loads(data["manifest"].item())
        sources = pool_meta["sources"]
        ranks = [f"rank_{s}" for s in sources]
        pool = pd.DataFrame({key: data[key] for key in keys + sources + ranks})
        future = pd.DataFrame({key: data[f"target_{key}"] for key in keys})
    assert (
        pool_meta["schema_version"] == 1
        and pool_meta["dataset_sha256"] == manifest["dataset_sha256"]
    )
    if (
        pool_meta["artifact_sha256"]["two_tower_base_weights"]
        != manifest["sha256"]["weights_trained.npz"]
    ):
        print(
            "Пул рассчитан по сохранённым весам курса. Открытый архив башен содержит другие веса."
        )
    return pool, future, pool_meta


def show_hit(target, ease_rankings, ease_history, titles_by_id):
    """Показываем позицию фактического просмотра и один фильм из той же истории."""
    hit = {
        "Фильм": titles_by_id.loc[target["item_id"]],
        "Место у EASE": ease_rankings["ease"]["target_rank"],
        "Башни с logQ · 6 эпох": ease_rankings["mean_hybrid_logq6"]["target_rank"],
        "Дата просмотра": target["last_watch_dt"],
    }
    shared = ease_history.set_index("Фильм")["shared_train_users"]
    note = (
        f"Из {target['train_users']} пользователей, смотревших «{hit['Фильм']}» до 16 августа, "
        f"«{shared.idxmax()}» посмотрели {shared.max()}."
    )
    present_table(
        pd.DataFrame([hit]).set_index("Фильм"),
        reveal="Открыть фильм и его место у обеих моделей",
        note=note,
    )


def pool_summary(pairs, future):
    """Сверяем размер пула с числом всех просмотров в каждом окне."""
    summary = pairs.groupby("split").agg(
        пользователей=("user_id", "nunique"),
        пар=("item_id", "size"),
        просмотров_в_пуле=("view", "sum"),
    )
    summary["всего_просмотров"] = future.groupby("split").size()
    summary["просмотров_вне_пула"] = summary.всего_просмотров - summary.просмотров_в_пуле
    return summary.rename(
        index={0: "Обучение", 1: "Проверка"},
        columns={
            "пользователей": "Людей",
            "пар": "Пар",
            "просмотров_в_пуле": "В пуле",
            "всего_просмотров": "Просмотров",
            "просмотров_вне_пула": "Вне пула",
        },
    ).rename_axis("Этап")


def pool_examples(user_pool, sources, flags, ranks, names_by_id):
    """Для каждого источника берём его первый фильм и первый уникальный для него фильм."""
    only_one = user_pool[flags].sum(axis=1).eq(1)
    ids = []
    for source in sources:
        ranked = user_pool.loc[user_pool[f"from_{source}"].eq(1)]
        ids.append(int(ranked[f"rank_{source}"].idxmin()))
        exclusive = ranked.loc[only_one.loc[ranked.index]]
        ids.extend(exclusive.nsmallest(1, f"rank_{source}").index)
    selected = user_pool.loc[list(dict.fromkeys(ids))].set_index("item_id")
    return selected[sources + flags + ranks].join(names_by_id).round(3)


def fit_ranker(x_train, labels, x_test):
    """Обучаем один логрег и возвращаем скоры пар до сигмоиды."""
    model = LogisticRegression(solver="newton-cholesky", C=1.0, tol=1e-10, max_iter=100)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x_train, labels)
        scores = model.decision_function(x_test)
    if not np.isfinite(scores).all() or not np.isfinite(model.coef_).all():
        raise ValueError("Проверьте признаки и сходимость логистической регрессии.")
    return scores, int(model.n_iter_[0])


def rank_positions(frame, score):
    """Места внутри каждого пула, привязанные к индексу исходной пары."""
    ordered = frame.sort_values(["user_id", score, "item_id"], ascending=[True, False, True])
    return (ordered.groupby("user_id", sort=False).cumcount() + 1).reindex(frame.index)


def compare_rankers(user_metrics, labels, reference, n_draws=10_000, seed=42):
    """Для всех сравнений повторно выбираем одних и тех же пользователей."""
    baseline = user_metrics[reference]
    differences = {}
    for key, name in labels.items():
        if key == reference:
            continue
        scores = user_metrics[key]
        if not scores.index.equals(baseline.index) or not scores.columns.equals(baseline.columns):
            raise ValueError("Нужны те же пользователи и метрики в том же порядке.")
        differences[name] = scores - baseline
    delta = 100 * pd.concat(differences, axis=1, names=["Признаки", "Метрика"])
    if not np.isfinite(delta.to_numpy()).all():
        raise ValueError("У каждого пользователя должны быть значения всех метрик.")
    draws = bootstrap_user_means(delta.to_numpy(), n_draws, seed)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "Разница, п. п.": delta.mean(),
            "От": low,
            "До": high,
            "Выше": (delta > 1e-10).sum(),
            "Без изменений": (delta.abs() <= 1e-10).sum(),
            "Ниже": (delta < -1e-10).sum(),
        }
    )


def plot_ranker_differences(comparison):
    """Средняя парная разница и 95%-й интервал при фиксированных моделях."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), sharex=True, sharey=True)
    lo, hi = comparison["От"].min(), comparison["До"].max()
    padding = (hi - lo) * 0.08 or 0.1
    for ax, metric in zip(axes, ["Recall@10", "NDCG@10"]):
        data = comparison.xs(metric, level="Метрика")
        ax.axvline(0, color=INK, ls="--", lw=1.1, zorder=1)
        for y, (_, row) in enumerate(data.iterrows()):
            x, left, right = row["Разница, п. п."], row["От"], row["До"]
            color = TEAL if y == 2 else NAVY
            ax.hlines(y, left, right, color=color, lw=2.2)
            ax.vlines([left, right], y - 0.06, y + 0.06, color=color, lw=1.5)
            ax.plot(x, y, "o", ms=8, color=color, mec="white", zorder=3)
            label = f"{x:+.2f}".replace(".", ",").replace("-", "−")
            ax.annotate(
                label,
                (x, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
        ax.set_yticks(range(len(data)), data.index)
        ax.set(xlim=(lo - padding, hi + padding), ylim=(len(data) - 0.55, -0.65))
        ax.set_title(metric, color=INK)
        ax.grid(axis="x", color=GRID, alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=9)
    fig.suptitle("Разница со стандартизацией по тем же пользователям", weight="bold")
    fig.supxlabel("Разница в процентных пунктах. Отрезок показывает 95%-й интервал.", fontsize=10)
    fig.tight_layout()
    plt.show()


def plot_positions(first_five, example_user):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    y = np.arange(len(first_five))
    ax.hlines(y, first_five.place_sasrec, first_five.place_ple, color=GRID, linewidth=3)
    ax.scatter(
        first_five.place_sasrec,
        y,
        s=90,
        facecolor="white",
        edgecolor=NAVY,
        linewidth=2,
        label="SASRec",
        zorder=2,
    )
    ax.scatter(first_five.place_ple, y, s=30, color=TEAL, marker="D", label="Логрег, PLE", zorder=3)
    ax.set_yticks(y, labels=first_five.title)
    ax.set_xticks(np.arange(1, first_five[["place_sasrec", "place_ple"]].to_numpy().max() + 1))
    ax.invert_yaxis()
    ax.set(
        xlabel="Место в общей выдаче (1 — первое)",
        title=f"Первые пять фильмов двух выдач для пользователя {example_user}",
    )
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    plt.show()


FILM_RU = {
    "Ford vs. Ferrari": "Ford против Ferrari",
    "Iron Man": "Железный человек",
    "My Dog Is an Idiot": "Моя собака Идиот",
    "Devyataev": "Девятаев",
}


def negative_example(examples, codes, item_vec, query_vec, temperature):
    """Один таргет контрольной недели, доступный каталог и оценки фиксированной модели."""
    row = examples[0]
    target = int(row["targets"][0])
    eligible = codes[~np.isin(codes, [target, *row["seen"]])]
    scores = item_vec["trained"] @ query_vec["trained"][0]
    assert examples[1]["user_id"] != row["user_id"] and examples[1]["targets"][0] in eligible
    return row, target, eligible, scores.astype(float) / temperature


def plot_negative_pairs(pairs, target_title):
    target_name = FILM_RU.get(target_title, target_title)
    target_share = pairs["Доля таргета"].to_numpy()
    rival_share = 1 - target_share
    np.testing.assert_allclose(-np.log(target_share), pairs["Лосс"])

    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    fig.subplots_adjust(left=0.13, right=0.90, top=0.84, bottom=0.20)
    y = np.arange(len(pairs))
    ax.barh(y, target_share, height=0.78, color="#177B80")
    ax.barh(y, rival_share, left=target_share, height=0.78, color="#F2C583")

    for i, row in pairs.iterrows():
        rival_name = FILM_RU.get(row["Негатив"], row["Негатив"])
        for start, share, name, color in [
            (0, target_share[i], target_name, "white"),
            (target_share[i], rival_share[i], rival_name, INK),
        ]:
            percent = f"{100 * share:.1f} %".replace(".", ",")
            name_label = fill(name, width=12 if share < 0.16 else 22)
            ax.text(
                start + share / 2,
                i,
                f"{name_label}\n{percent}",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
        ce = f"{row['Лосс']:.3f}".replace(".", ",")
        ax.text(1.025, i, ce, ha="left", va="center", weight="bold", color=INK)

    ax.set_xlim(0, 1)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.set_yticks(y, labels=pairs["Выбор"])
    ax.set_xticks(np.linspace(0, 1, 5), labels=["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Доля в softmax пары")
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.text(0, 1.055, "Таргет", transform=ax.transAxes, ha="left", weight="bold", color="#177B80")
    ax.text(1, 1.055, "Негатив", transform=ax.transAxes, ha="right", weight="bold", color="#825016")
    ax.text(1.025, 1.055, "Лосс", transform=ax.transAxes, ha="left", weight="bold")
    plt.show()


def plot_mixed_pool(names, mixed_shares):
    # Четыре столбца одного softmax. Здесь сумма всех четырёх долей равна единице.
    roles = ["Таргет"] + ["Негатив"] * (len(names) - 1)
    names = [FILM_RU.get(name, name) for name in names]
    labels = [f"{role} · {name}" for role, name in zip(roles, names)]
    fig, ax = plt.subplots(figsize=(10.4, 3.5), layout="constrained")
    y = np.arange(len(names))
    ax.barh(y, mixed_shares, height=0.56, color=["#177B80"] + ["#F2C583"] * (len(names) - 1))
    for i, share in enumerate(mixed_shares):
        percent = f"{100 * share:.1f} %".replace(".", ",")
        ax.annotate(
            percent,
            (share, i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=10,
        )
    pool_title = (
        "Один softmax по четырём фильмам"
        if len(names) == 4
        else f"Один softmax по всем фильмам пула (N = {len(names)})"
    )
    ax.set_title(pool_title, loc="left")
    ax.set_yticks(y, labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 5), labels=["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Доля в общем softmax")
    ax.tick_params(axis="both", length=0, pad=5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    plt.show()


def plot_margins(margins):
    limit = max(float(np.max(np.abs(values))) for values in margins.values()) + 0.001
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(9.2, 3.4), layout="constrained"
    )
    for ax, (label, values) in zip(axes, margins.items()):
        ax.hist(
            values,
            bins=np.linspace(-limit, limit, 25),
            color=NAVY if label == "До обучения" else TEAL,
            edgecolor="white",
        )
        ax.axvline(0, color="black", linewidth=1)
        ax.set(title=label, xlabel="Оценка просмотра минус оценка альтернативы")
        print(f"{label}: выше оценка просмотра в {(values > 0).sum()} из {len(values)} сравнений.")
    axes[0].set_ylabel("Число историй")
    plt.show()


def build_lists(vectors, codes, n_lists):
    with threadpool_limits(limits=1):
        coarse = MiniBatchKMeans(
            n_clusters=n_lists, batch_size=1024, n_init=3, random_state=17
        ).fit(vectors)
    centres = coarse.cluster_centers_
    lists = [codes[coarse.labels_ == j] for j in range(n_lists)]
    assert sum(map(len, lists)) == len(codes)
    return centres, lists


def plot_list_sizes(lists, n_items):
    n_lists = len(lists)
    sizes = np.sort([len(group) for group in lists])[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    ax.bar(np.arange(1, n_lists + 1), sizes, color=TEAL, width=0.78)
    ax.axhline(n_items / n_lists, color=NAVY, ls="--", label="Средний размер списка")
    ax.set(
        xticks=[1, 8, 16, 24, 32],
        xlabel="Списки от самого большого к самому маленькому",
        ylabel="Фильмов",
        title="При одинаковом числе открытых списков объём поиска может отличаться",
    )
    ax.legend()
    plt.show()


def indexed_search(query, seen, nprobe, centres, lists, vectors):
    distances = np.sum((centres - query) ** 2, axis=1)
    opened = np.argsort(distances, kind="stable")[:nprobe]
    candidate_codes = np.concatenate([lists[j] for j in opened])
    candidate_scores = np.einsum("ij,j->i", vectors[candidate_codes - 1], query)
    return top_codes(candidate_scores, candidate_codes, seen), len(candidate_codes)


def benchmark_index(vectors, queries, examples, codes, centres, lists, probes):
    n_lists = len(lists)
    bench_rows = []
    with threadpool_limits(limits=1):
        exact = [
            retrieve(vectors, queries[row], e["seen"], codes) for row, e in enumerate(examples)
        ]
        for nprobe in probes:
            results = []
            for row, e in enumerate(examples):
                found, examined = indexed_search(
                    queries[row], e["seen"], nprobe, centres, lists, vectors
                )
                target = set(e["targets"])
                results.append(
                    [
                        len(set(found) & set(exact[row])) / 10,
                        len(set(found) & target) / len(target) if target else np.nan,
                        examined,
                    ]
                )
                if nprobe == n_lists:
                    np.testing.assert_array_equal(found, exact[row])
            ann, watch_hits, examined_counts = np.asarray(results).T
            watch = np.nanmean(watch_hits) if np.isfinite(watch_hits).any() else np.nan
            ann, count = ann.mean(), examined_counts.mean()
            bench_rows.append(
                {
                    "Открыто списков": nprobe,
                    "ANN Recall@10": ann,
                    "Recall@10 по просмотрам": watch,
                    "Оценено фильмов": count,
                    "Доля каталога": count / len(codes),
                }
            )
    return pd.DataFrame(bench_rows).set_index("Открыто списков")


def plot_ann_benchmark(bench):
    fig, (ax, cost) = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    for label, style in [("ANN Recall@10", "o-"), ("Recall@10 по просмотрам", "s--")]:
        ax.plot(bench.index, bench[label], style, label=label)
    ax.set(
        xlabel="Открыто списков",
        ylabel="Средняя доля",
        ylim=(0, 1.05),
        title="Сходство с точным поиском и попадания",
    )
    ax.legend()
    cost.plot(bench.index, 100 * bench["Доля каталога"], "o-", color=TEAL)
    cost.set(
        xlabel="Открыто списков",
        ylabel="Оценено фильмов, % каталога",
        ylim=(0, 105),
        title="Сколько кандидатов пришлось оценить",
    )
    for panel in (ax, cost):
        panel.set_xscale("log", base=2)
        panel.set_xticks(bench.index, labels=bench.index)
        panel.grid(axis="y", color=GRID, linewidth=0.6)
        panel.set_axisbelow(True)
    plt.show()


def print_cold_counts(counts):
    print(
        f"За неделю {counts['raw_week_pairs']:,} пар «пользователь — фильм».",
        f"На новые ID пришлось {counts['raw_new_item_pairs']:,} пар.",
    )
    print(
        "Разных новых ID:",
        counts["raw_new_item_ids"],
        "· пар с новым фильмом у пользователей с историей:",
        counts["warm_user_new_item_pairs"],
    )


def bootstrap_user_means(user_differences, n_draws, bootstrap_seed):
    n_users_holdout, n_metrics = user_differences.shape
    rng = np.random.default_rng(bootstrap_seed)
    bootstrap_means = np.empty((n_draws, n_metrics))
    for start in range(0, n_draws, 100):
        stop = min(start + 100, n_draws)
        sampled = rng.integers(0, n_users_holdout, size=(stop - start, n_users_holdout))
        bootstrap_means[start:stop] = user_differences[sampled].mean(axis=1)
    return bootstrap_means


def _flow_diagram(width, height, size):
    """Единая легенда для схем. Вход, вычисление, вектор и обучение."""
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    colors = {
        "input": ("#E9F6EE", "#50866E"),
        "encoder": ("#EAF1FD", "#567BA7"),
        "vector": ("#F2EDFC", "#8975AD"),
        "score": ("#F3F6FA", "#70869C"),
        "loss": ("#FFF3DD", "#BA8126"),
    }

    def card(x, y, w, h, kind, title, detail):
        fill_color, border = colors[kind]
        rect = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.015,rounding_size=0.09",
            linewidth=1.3,
            edgecolor=border,
            facecolor=fill_color,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h * 0.695,
            title,
            ha="center",
            va="center",
            fontsize=13.0,
            weight="bold",
            color="#163052",
        )
        ax.text(
            x + w / 2,
            y + h * 0.298,
            detail,
            ha="center",
            va="center",
            fontsize=11.4,
            color="#263F58",
            linespacing=1.22,
        )

    def arrow(start, end):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#566E81",
                "linewidth": 1.5,
                "mutation_scale": 14,
                "shrinkA": 1,
                "shrinkB": 2,
            },
        )

    return ax, card, arrow


def ple_splits(values, labels, n_bins=5):
    """Три способа выбрать границы по одному столбцу обучающих пар."""
    x = np.asarray(values, dtype=float)
    low, high = x.min(), x.max()
    if low == high:
        raise ValueError("У постоянного признака нет интервалов. Уберите его из сравнения.")

    tree = DecisionTreeClassifier(max_leaf_nodes=n_bins, min_samples_leaf=0.02, random_state=42)
    tree.fit(x[:, None], labels)
    internal = tree.tree_.children_left != tree.tree_.children_right
    thresholds = tree.tree_.threshold[internal]
    return {
        "width": np.linspace(low, high, n_bins + 1),
        "ple": np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1))),
        "tree": np.unique(np.r_[low, thresholds, high]),
    }


def _decimal(value, precision=3):
    return f"{value:.{precision}f}".replace(".", ",").replace("-", "−")


def plot_feature_types(card, embedding, tags, genre_names, row, sources, k):
    """Какие признаки описывают фильм, а какие зависят и от пользователя."""
    ax, box, arrow = _flow_diagram(12, 6, (12, 6))
    for pos, heading in [(1.55, "Исходные данные"), (5.45, "Что делаем"), (9.87, "Результат")]:
        ax.text(pos, 5.79, heading, ha="center", color=NAVY, fontsize=14, weight="bold")

    def lane(y, left, middle, right):
        box(0.06, y, 3.03, 1.03, "input", *left)
        box(3.49, y, 3.92, 1.03, "encoder", *middle)
        box(7.81, y, 4.12, 1.03, "vector", *right)
        for start in [3.1, 7.42]:
            arrow((start, y + 0.51), (start + 0.37, y + 0.51))

    def caption(y, text):
        ax.text(0.07, y, text, fontsize=12, ha="left", weight="bold", color=TEAL)

    caption(5.33, f"Башня фильма   ·   {card.title}")
    coords = "   ".join(_decimal(x) for x in embedding[:3])
    lane(
        4.12,
        ("Категория", f"ID фильма   {card.item_id}"),
        ("Строка в таблице", f"Внутренний код   {card.name}"),
        (f"Эмбеддинг   ·   {len(embedding)} числа", f"{coords}   …"),
    )
    selected = np.flatnonzero(tags)
    genre = genre_names[selected[0]]
    lane(
        2.94,
        ("Набор категорий", card.genres),
        ("Multi-hot", "По столбцу на жанр"),
        (f"{len(tags)} флагов жанра", f"{genre} = 1   ·   нулей: {len(tags) - len(selected)}"),
    )

    caption(2.53, f"Ранжировщик   ·   пользователь {int(row.user_id)}   ·   {card.title}")
    ranks = [int(row[f"rank_{s}"]) for s in sources]
    flags = [int(row[f"from_{s}"]) for s in sources]
    assert flags == [int(rank <= k) for rank in ranks]
    lane(
        1.33,
        ("Число", f"Популярность   {int(row['popular'])}"),
        ("Логарифм", f"ln(1 + {int(row['popular'])})"),
        ("До стандартизации", _decimal(np.log1p(row["popular"]))),
    )
    lane(
        0.15,
        ("Места в выдаче", "    |    ".join(map(str, ranks))),
        (f"Вошёл в top-{k}?", "По одному ответу на модель"),
        ("Бинарные признаки", "     |     ".join(map(str, flags))),
    )
    plt.show()


def plot_ple_splits(values, x, splits, encode):
    """На общей оси сравниваем разрезы шкалы, заполнение интервалов и плотность данных."""
    fig, ax = plt.subplots(figsize=(12, 5.35))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    ax.set(xlim=(0, 12), ylim=(0, 5.35))
    ax.axis("off")
    lo, hi = min(values), max(values)

    def position(v):
        return 2.0 + 5.55 * (v - lo) / (hi - lo)

    ax.text(0.03, 4.92, "Границы", fontsize=14, weight="bold", color=NAVY)
    ax.text(
        4.75, 4.92, "Косинус у обучающих пар", fontsize=14, weight="bold", ha="center", color=NAVY
    )
    ax.text(
        9.93, 4.92, "PLE до стандартизации", fontsize=14, weight="bold", ha="center", color=NAVY
    )
    counts, bounds = np.histogram(values, bins=65)
    ax.bar(
        position(bounds[:-1]),
        counts / counts.max() * 0.84,
        width=5.55 / len(counts),
        bottom=3.82,
        align="edge",
        color="#AEC6E4",
    )
    ax.text(
        9.93,
        4.07,
        f"Diagnosis   ·   x = {_decimal(x, 4)}",
        ha="center",
        fontsize=14,
        weight="bold",
        color="#A45211",
    )
    ax.plot([position(x)] * 2, [0.73, 4.73], color=OCHRE, lw=2, linestyle="--", zorder=5)
    names = {"width": "Равная ширина", "ple": "Квантили", "tree": "Дерево"}
    for i, (method, edges) in enumerate(splits.items()):
        y = 3.18 - i * 1.06
        p = encode([x], edges)[0]
        ax.text(0.03, y, names[method], va="center", fontsize=12.4, weight="bold", color=NAVY)
        ax.barh(y, 5.55, height=0.38, left=2, color="#E5ECF6")
        ax.barh(y, position(x) - 2, height=0.38, left=2, color="#7EC9B8")
        for edge in edges:
            ax.plot([position(edge)] * 2, [y - 0.24, y + 0.24], color=NAVY, lw=1.6)
        for j, v in enumerate(p):
            x0 = 8.15 + j * 0.89
            color = TEAL if v == 1 else ("#FFF0D6" if v > 0 else "#E7EEF6")
            ax.barh(y, 0.82, height=0.56, left=x0 - 0.41, color=color)
            ax.text(
                x0,
                y,
                str(int(v)) if v in (0, 1) else _decimal(v),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if v == 1 else NAVY,
                weight="bold",
            )
        if method == "width":
            for edge in edges:
                ax.text(
                    position(edge),
                    y - 0.48,
                    _decimal(edge, 2),
                    ha="center",
                    fontsize=10.5,
                    color=NAVY,
                )
    ax.text(
        0.03,
        0.22,
        "Высота столбиков показывает, где больше пар.   "
        "Вертикальные штрихи отмечают границы интервалов.",
        color=NAVY,
        fontsize=12,
    )
    plt.show()


def plot_ranker_inputs(rows, fractions, flags):
    """Одна и та же пара до преобразования, после него и на входе в логистическую регрессию."""
    ax, _, _ = _flow_diagram(12, 5.55, (12, 5.55))
    heads = ["Популярность", "SASRec", "Две башни"]
    step = 2.94
    for j, head in enumerate(heads):
        ax.text(4.51 + step * j, 5.19, head, ha="center", color=NAVY, fontsize=14, weight="bold")

    def draw_row(y, label, numbers, fill, *, highlight_last=False, is_fraction=False):
        ax.text(0.06, y, label, fontsize=12.1, color=NAVY, va="center", weight="bold")
        for j, block in enumerate(np.split(numbers, 3)):
            centre = 4.51 + step * j
            ax.barh(y, 2.86, height=0.65, left=centre - 1.43, color=fill)
            for k, v in enumerate(block):
                if float(v).is_integer():
                    text = str(int(v))
                elif is_fraction and v < 0.001:
                    text = "<0,001"
                elif is_fraction and v > 0.999:
                    text = ">0,999"
                else:
                    precision = 3 if is_fraction or len(block) == 1 else 2
                    text = _decimal(v, precision)
                offset = (k - (len(block) - 1) / 2) * 0.565
                # Сравниваем одну координату до и после стандартизации.
                focus = highlight_last and j == 2 and k == len(block) - 1
                marker = dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=1.6)
                ax.text(
                    centre + offset,
                    y,
                    text,
                    color=TEAL if focus else "#152F50",
                    ha="center",
                    va="center",
                    fontsize=12.8 if len(block) == 1 else 10.4,
                    weight="bold" if focus else "normal",
                    bbox=marker if focus else None,
                )

    for values in rows.values():
        np.testing.assert_array_equal(values[-3:], flags)
    draw_row(4.62, "Исходные оценки", rows["raw"][:-3], "#E3F3EB")
    draw_row(3.88, "Стандартизация (z)", rows["std"][:-3], "#E7F0FD")
    draw_row(3.13, "log1p для популярности\nзатем z для всех трёх", rows["log"][:-3], "#E7F0FD")
    draw_row(2.23, "Доли PLE", fractions, "#FFF2DC", highlight_last=True, is_fraction=True)
    draw_row(1.48, "PLE → z", rows["ple"][:-3], "#EEEAFB", highlight_last=True)
    draw_row(0.57, "Флаги во всех версиях", flags, "#E3F3EB")
    plt.show()


def plot_pool_flow(user_pool, sources, film_id, title, k):
    """Один кандидат из общего пула. Ранги, флаги и оценки берём из данных."""
    row = user_pool.set_index("item_id").loc[film_id]
    names = {"popular": "По популярности", "sasrec": "SASRec", "dssm": "Две башни"}
    flags = [int(row[f"from_{s}"]) for s in sources]
    counts = [int(user_pool[f"from_{s}"].sum()) for s in sources]
    ax, card, arrow = _flow_diagram(12, 5.85, (11.8, 5.55))
    ax.text(
        6,
        5.47,
        f"Как «{title}» попал в пул кандидатов пользователя {int(row.user_id)}?",
        color=NAVY,
        fontsize=15,
        weight="bold",
        ha="center",
    )
    for x, name, flag in zip((2, 6, 10), sources, flags):
        rank = f"{int(row['rank_' + name]):,}".replace(",", " ")
        verdict = "входит" if flag else "не входит"
        card(
            x - 1.86,
            4.03,
            3.72,
            1.02,
            "input" if flag else "score",
            names[name],
            f"Место {rank} · {verdict} в top-{k}",
        )
        arrow((x, 4.01), (x, 3.60))
    card(
        0.65,
        2.55,
        10.7,
        1.0,
        "encoder",
        f"Объединяем по ID  ·  {sum(counts)} мест → {len(user_pool)} разных фильмов",
        f"У «{title}» ID {film_id}. Для этого фильма оставляем одну строку.",
    )
    for x in (3, 9):
        arrow((x, 2.53), (x, 2.12))
    values = "    |    ".join(
        f"{row[s]:.3f}".replace(".", ",") if s != "popular" else str(int(row[s])) for s in sources
    )
    card(
        0.14, 1.02, 5.72, 1.05, "vector", "Кто предложил фильм?", "    |    ".join(map(str, flags))
    )
    card(6.14, 1.02, 5.72, 1.05, "vector", "Как его оценила каждая модель?", values)
    ax.text(
        6,
        0.46,
        "Ранжировщик получает все шесть признаков для каждой пары «пользователь — фильм».",
        fontsize=12,
        ha="center",
        weight="bold",
        color=NAVY,
    )
    plt.show()


def plot_architecture(
    histories,
    candidate_ids,
    genre_count,
    params,
    q,
    v,
    scores,
    target_columns,
    temperature,
    loss,
    catalog_size,
    history_length,
):
    """Путь двух входов на примере сохранённых весов и трёх строк KION."""
    ax, card, arrow = _flow_diagram(12, 8.3, (11.8, 8.1))
    q_width = params["history_id.weight"].shape[1]
    item_width = params["item_id.weight"].shape[1]
    q_hidden = params["query_mlp.0.weight"].shape[0]
    v_hidden = params["item_mlp.0.weight"].shape[0]
    b, m = scores.shape
    d = q.shape[1]
    first_history = ("… → " if len(histories[0]) > 3 else "") + " → ".join(
        map(str, histories[0][-3:])
    )
    ids = ", ".join(map(str, candidate_ids))
    target = int(target_columns[0])
    pair = scores[0, target].item()
    ax.text(3, 8.08, "История  ·  query()", ha="center", weight="bold", fontsize=15, color=NAVY)
    ax.text(9, 8.08, "Фильм  ·  item()", ha="center", weight="bold", fontsize=15, color=NAVY)
    card(
        0.35,
        6.95,
        5.3,
        0.88,
        "input",
        f"Истории  ·  {b} × {history_length}",
        f"История 1 без PAD  ·  {first_history}",
    )
    card(
        6.35,
        6.95,
        5.3,
        0.88,
        "input",
        f"Разные фильмы в батче  ·  {m}",
        f"Коды фильмов  ·  {ids}",
    )
    card(
        0.35,
        5.34,
        5.3,
        1.20,
        "encoder",
        "history_id  →  среднее без PAD",
        f"Сеть  {q_width} → {q_hidden} → {d}   ·   L2-нормировка",
    )
    card(
        6.35,
        5.34,
        5.3,
        1.20,
        "encoder",
        f"item_id ({item_width})  +  жанры ({genre_count})",
        f"Сеть  {item_width + genre_count} → {v_hidden} → {v.shape[1]}   ·   L2-нормировка",
    )
    card(
        0.35,
        4.04,
        5.3,
        0.88,
        "vector",
        f"Векторы историй  Q  [{b} × {d}]",
        f"Первая история  q = [{q[0, 0].item():.2f}, {q[0, 1].item():.2f}, …]",
    )
    card(
        6.35,
        4.04,
        5.3,
        0.88,
        "vector",
        f"Векторы фильмов  V  [{m} × {d}]",
        f"Таргет первой строки  v = [{v[target, 0].item():.2f}, {v[target, 1].item():.2f}, …]",
    )
    for x in (3, 9):
        arrow((x, 6.95), (x, 6.54))
        arrow((x, 5.34), (x, 4.92))
    matrix_box = FancyBboxPatch(
        (1.05, 1.87),
        9.9,
        1.7,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=0.9,
        edgecolor="#70869C",
        facecolor="#F5F8FC",
    )
    ax.add_patch(matrix_box)
    ax.text(1.38, 3.11, f"Q @ V.T  →  матрица {b} × {m}", fontsize=13, weight="bold")
    ax.text(1.38, 2.64, "Строка — история, столбец — фильм.", fontsize=11)
    ax.text(1.38, 2.28, f"В рамке — таргет. Для строки 1  ·  {pair:.3f}", fontsize=10)
    cell_w, cell_h = 2.63 / m, 0.99 / b
    for j, code in enumerate(candidate_ids):
        ax.text(7.86 + (j + 0.5) * cell_w, 3.32, str(code), ha="center", va="center", fontsize=11)
    for i, correct in enumerate(target_columns.tolist()):
        cy = 3.15 - (i + 0.5) * cell_h
        ax.text(7.72, cy, f"История {i + 1}", ha="right", va="center", fontsize=11)
        for j in range(m):
            left = 7.86 + j * cell_w
            ax.add_patch(
                plt.Rectangle(
                    (left, cy - cell_h / 2),
                    cell_w,
                    cell_h,
                    facecolor="white",
                    edgecolor="#CFD8DE",
                    linewidth=0.7,
                )
            )
            if j == correct:
                ax.add_patch(
                    plt.Rectangle(
                        (left + 0.025, cy - cell_h / 2 + 0.02),
                        cell_w - 0.05,
                        cell_h - 0.04,
                        fill=False,
                        edgecolor=TEAL,
                        linewidth=2.1,
                    )
                )
            ax.text(
                left + cell_w / 2,
                cy,
                f"{scores[i, j].item():.3f}",
                ha="center",
                va="center",
                fontsize=11,
                weight="bold" if j == correct else "normal",
            )
    arrow((3, 4.04), (4.4, 3.57))
    arrow((9, 4.04), (7.6, 3.57))
    labels = ", ".join(map(str, target_columns.tolist()))
    catalog = f"{catalog_size:,}".replace(",", " ")
    card(
        0.35,
        0.13,
        5.3,
        1.18,
        "loss",
        f"Обучение  ·  делим оценки на {temperature:g}",
        f"Столбцы таргетов  [{labels}]  ·  лосс {loss.item():.3f}",
    )
    card(
        6.35,
        0.13,
        5.3,
        1.18,
        "encoder",
        "Выдача  ·  меняем набор фильмов",
        f"Каталог из {catalog} фильмов → фильтр → top-K",
    )
    arrow((4.4, 1.87), (3, 1.31))
    arrow((7.6, 1.87), (9, 1.31))
    plt.show()


def plot_genre_flags(flags):
    """Фрагмент матрицы multi-hot. Коды карточек сохраняем при одинаковых названиях."""
    from matplotlib.colors import ListedColormap

    fig, ax = plt.subplots(figsize=(8, 2.45), layout="constrained")
    ax.imshow(
        flags.to_numpy(), cmap=ListedColormap(["#EAF1F7", TEAL]), vmin=0, vmax=1, aspect="auto"
    )
    ax.set_xticks(range(len(flags.columns)), flags.columns)
    ax.set_yticks(range(len(flags.index)), flags.index)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    for (row, col), value in np.ndenumerate(flags.to_numpy()):
        ax.text(
            col,
            row,
            str(int(value)),
            ha="center",
            va="center",
            weight="bold",
            color="white" if value else INK,
            fontsize=12,
        )
    for idx in range(1, len(flags)):
        ax.axhline(idx - 0.5, color="white", lw=2)
    for idx in range(1, len(flags.columns)):
        ax.axvline(idx - 0.5, color="white", lw=2)
    ax.set_title("Какие жанры есть у каждой карточки", loc="left", pad=12)
    plt.show()


def plot_count_scale(counts):
    """Один и тот же обучающий каталог в исходном и логарифмическом масштабе."""
    values = np.asarray(counts)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), layout="constrained")
    for ax, data, label, color in zip(
        axes,
        [values, np.log1p(values)],
        ["Пользователей до 16 августа", "ln(1 + число пользователей)"],
        [NAVY, TEAL],
    ):
        ax.hist(data, bins=32, color=color, edgecolor="white", linewidth=0.6)
        ax.set_xlabel(label)
        ax.set_ylabel("Число фильмов")
        ax.locator_params(axis="x", nbins=5)
        ax.ticklabel_format(useOffset=False, style="plain", axis="x")
    fig.suptitle("Один каталог в двух шкалах", color=INK, weight="bold")
    plt.show()


def load_full_ranking(path, pool_meta):
    """Проверяем, на каких данных, кангенах и кандидатах получены таблицы."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Положите kion_full_ranking.json рядом с kion_ranking_pool.npz в {path.parent}"
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    data = report["protocol"]
    for field in (
        "dataset_sha256",
        "catalog_sha256",
        "catalog_size",
        "sources",
        "source_k",
        "windows",
    ):
        if data[field] != pool_meta[field]:
            raise ValueError(f"Пул и полный расчёт расходятся по полю {field}")
    if data["weights"] != pool_meta["artifact_sha256"]:
        raise ValueError("Для полного расчёта использовались другие веса кангенов.")
    if (
        data["sample_sha256"]
        != hashlib.sha256(path.with_name("kion_ranking_pool.npz").read_bytes()).hexdigest()
    ):
        print("Учебный пул пересобран. Блок ниже относится к сохранённому запуску курса.")
    cohorts = report["cohorts"]
    assert cohorts["rolling"]["users"] + cohorts["cold"]["users"] == cohorts["all"]["users"]
    assert cohorts["warm"]["users"] + cohorts["new"]["users"] == cohorts["rolling"]["users"]
    for key, positions in report["warm_fit_rolling_test_positions"].items():
        test = report["models"]["warm"]["test"]
        summed = [sum(positions[k]) for k in ("recall", "ndcg")]
        assert np.allclose(summed, test["rolling"]["mean"][key], atol=1e-12, rtol=0)
        mixed = np.average(
            [summed, cohorts["cold"]["popular"]],
            axis=0,
            weights=[cohorts[k]["users"] for k in ("rolling", "cold")],
        )
        assert np.allclose(mixed, test["all"]["mean"][key], atol=1e-12, rtol=0)
    return report


def plot_ple_effect(report):
    """Один и тот же контраст на разных аудиториях и обучающих наборах."""
    rows = [
        ("pilot", "pilot"),
        ("pilot", "active"),
        ("active", "active"),
        ("warm", "warm"),
        ("warm", "rolling"),
        ("warm", "all"),
    ]
    ci = [report["models"][a]["test"][b]["vs_std_pp"]["ple"] for a, b in rows]
    labels = [
        f"{report['protocol']['groups'][a]:,} → {report['cohorts'][b]['users']:,}".replace(",", " ")
        for a, b in rows
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.45), sharey=True, sharex=True)
    for j, ax in enumerate(axes):
        ax.axvline(0, color=INK, ls="--", lw=1.1)
        for i, record in enumerate(ci):
            x, low, high = (record[k][j] for k in ("delta", "low", "high"))
            color = TEAL if i == 4 else NAVY
            ax.hlines(i, low, high, color=color, lw=2.3)
            ax.vlines([low, high], i - 0.1, i + 0.1, color=color, lw=1.4)
            ax.plot(x, i, "o", ms=8, mec="white", color=color, zorder=3)
            label = f"{x:+.2f}".replace(".", ",").replace("-", "−")
            ax.annotate(
                label,
                (max(0, high), i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
            )
        ax.set_yticks(range(len(ci)), labels)
        ax.set(ylim=(len(ci) - 0.45, -0.55), xlim=(-0.4, 1.75))
        ax.set_title(report["metric_order"][j])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.axhline(2.5, color=GRID, lw=1)
        ax.set_xticks([0, 0.5, 1, 1.5], ["0", "0,5", "1,0", "1,5"])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, alpha=0.5)
    axes[0].set_ylabel("Обучение → проверка, человек")
    fig.suptitle("PLE по сравнению со стандартизацией", weight="bold")
    fig.supxlabel("Разница в процентных пунктах. Отрезки показывают 95%-е интервалы.", fontsize=10)
    fig.tight_layout()
    plt.show()


def plot_ple_positions(difference):
    """Позиции 1–10 и их вклад в изменение метрик на тех же пользователях."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, col, title, fmt in zip(
        axes,
        ["hits", "ndcg"],
        ["Изменение числа попаданий", "Вклад в разницу NDCG@10, п. п."],
        ["+.0f", "+.2f"],
    ):
        vals = difference[col]
        colors = [TEAL if x >= 0 else OCHRE for x in vals]
        ax.axhline(0, color=INK, lw=1)
        bars = ax.bar(vals.index, vals, color=colors, width=0.71)
        labels = [format(x, fmt).replace("-", "−").replace(".", ",") for x in vals]
        ax.bar_label(bars, labels=labels, fontsize=8.5, padding=3)
        ax.set_xticks(vals.index)
        ax.set_xlabel("Позиция в выдаче")
        ax.set_title(title, fontsize=11)
        ax.margins(y=0.20, x=0.045)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    fig.suptitle("Где PLE добавил и потерял попадания", weight="bold")
    fig.tight_layout()
    plt.show()


def show_card_vectors(codes, seen_vectors, item_vectors, outputs):
    """Первые три координаты. Последний столбец уже учитывает жанры."""

    def preview(matrix):
        return [" · ".join(f"{x:.3f}" for x in row) for row in matrix.tolist()]

    frame = pd.DataFrame(
        {
            "Код": list(codes),
            "В истории (history_id)": preview(seen_vectors[:, :3]),
            "В карточке (item_id)": preview(item_vectors[:, :3]),
            "Выход item()": preview(outputs[:, :3]),
        }
    )
    present_table(frame.set_index("Код"))
