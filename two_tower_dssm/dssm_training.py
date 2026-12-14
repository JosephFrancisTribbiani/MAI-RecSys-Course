"""Две башни на KION. Как модель учится по истории просмотров?

Для первого знакомства достаточно начала файла.
    TwoTower.query   → вектор истории q
    TwoTower.item    → вектор фильма v
    batch_scores     → оценка каждой пары и номер столбца с таргетом
    train_network    → лосс и обновление весов обеих башен

Пример из семинара. У трёх строк таргеты с кодами [6684, 2993, 6684].
Оставляем два столбца [2993, 6684].
Нумеруем столбцы с нуля. Для трёх строк получаем метки [1, 0, 1].
Это внутренние коды фильмов. Их соответствие item_id хранится в каталоге.
"""

import copy
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F

# %% Две башни и один шаг обучения


class TwoTower(nn.Module):
    """Два энкодера учатся вместе. Чем больше q · v, тем выше фильм в выдаче."""

    def __init__(self, n_items, n_genres, dimension=32, id_dropout=0.1):
        super().__init__()
        self.id_dropout = id_dropout

        # У одного фильма две роли и две отдельные таблицы эмбеддингов.
        # Нулевая строка в обеих таблицах всегда заполнена нулями.
        self.history_id = nn.Embedding(n_items + 1, dimension, padding_idx=0)
        self.item_id = nn.Embedding(n_items + 1, dimension, padding_idx=0)

        # На KION история даёт 32 числа, карточка фильма — 32 + 155.
        # Обе сети возвращают по 32 числа, чтобы можно было сравнить векторы.
        self.query_mlp = nn.Sequential(
            nn.Linear(dimension, 64), nn.ReLU(), nn.Linear(64, dimension)
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(dimension + n_genres, 64), nn.ReLU(), nn.Linear(64, dimension)
        )

    def query(self, history):
        """Левая башня. Для каждой строки истории строим один вектор q."""
        # История [0, 0, A, B]. В среднем участвуют только A и B.
        viewed = history.ne(0)
        embeddings = self.history_id(history)
        total = (embeddings * viewed.unsqueeze(-1)).sum(dim=1)
        count = viewed.sum(dim=1, keepdim=True).clamp_min(1)
        mean = total / count

        # После нормировки скалярное произведение равно косинусу угла между векторами.
        return F.normalize(self.query_mlp(mean), dim=-1)

    def item(self, ids, genres):
        """Правая башня. Для каждой карточки строим один вектор фильма v."""
        if self.training:
            # ID dropout. Иногда прячем ID, чтобы сеть училась работать по жанрам.
            hide_id = torch.rand(ids.shape, device=ids.device) < self.id_dropout
            ids = ids.masked_fill(hide_id, 0)

        id_vectors = self.item_id(ids)
        cards = torch.cat([id_vectors, genres], dim=-1)
        return F.normalize(self.item_mlp(cards), dim=-1)


def batch_scores(network, rows, histories, genres, temperature, log_q=None):
    """Из B примеров и M разных таргетов получаем B × M логитов и B меток."""
    # В историю не попадает ни один просмотр в день таргета.
    history = histories.before(histories.user_starts[rows], histories.day_starts[rows])
    targets = histories.codes[rows].long()

    # [6684, 2993, 6684] → фильмы [2993, 6684], столбцы [1, 0, 1].
    # Строки сохраняем. Две копии одного фильма не должны быть негативами друг для друга.
    films, labels = torch.unique(targets, sorted=True, return_inverse=True)

    q = network.query(history)  # [3, 32] в примере
    v = network.item(films, genres[films])  # [2, 32]
    scores = q @ v.T  # [3, 2]
    logits = scores / temperature

    if log_q is not None:
        # Одна поправка на весь столбец, в том числе в строках, где фильм — таргет.
        logits = logits - log_q[films]
    return logits, labels


def train_network(
    network,
    histories,
    genres,
    schedule,
    *,
    epochs,
    batch_size,
    temperature,
    lr,
    replay=False,
    log_q_by_size=None,
    after_epoch=None,
):
    """Одна эпоха — один проход по всем примерам с историей.

    Первый запуск сохраняет порядок строк и состояние генератора для ID dropout.
    С replay=True используем их повторно, чтобы сравнить модели на тех же батчах.
    """
    device = genres.device
    all_rows = torch.as_tensor(histories.eligible, device=device)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    epoch_log = []
    steps = 0
    started = perf_counter()

    for epoch in range(1, epochs + 1):
        network.train()
        order = _epoch_order(all_rows, schedule, epoch, replay)
        total_loss = torch.zeros((), device=device)

        for indices in order.split(batch_size):
            rows = all_rows[indices].long()
            # Для неполного батча шанс встретить фильм другой.
            log_q = None if log_q_by_size is None else log_q_by_size[len(rows)]
            logits, labels = batch_scores(network, rows, histories, genres, temperature, log_q)

            # cross_entropy сама применяет log_softmax и берёт столбец таргета.
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # Градиенты проходят в обе башни через q @ v.T.
            optimizer.step()

            steps += 1
            total_loss += loss.detach() * len(rows)

        # У каждой строки одинаковый вес, даже если последний батч короче.
        mean_loss = total_loss.item() / len(all_rows)
        epoch_log.append({"epoch": epoch, "loss": mean_loss, "steps": steps})
        print(f"Эпоха {epoch}/{epochs}: средний лосс {mean_loss:.4f}, шагов {steps}")
        if after_epoch is not None:
            after_epoch(network, epoch, mean_loss, steps)

    training_seconds = perf_counter() - started
    assert steps == epochs * ((len(all_rows) + batch_size - 1) // batch_size)
    print(f"Обучение: {training_seconds / 60:.1f} мин.")
    network.eval()
    return epoch_log, steps, training_seconds


# %% Что меняется, если заменить одну из башен?
class GenresOnlyCandidate(TwoTower):
    """Убираем ID только у кандидата. Прошлые просмотры по-прежнему кодируем по ID."""

    def __init__(self, base):
        nn.Module.__init__(self)
        self.history_id = copy.deepcopy(base.history_id)
        self.query_mlp = copy.deepcopy(base.query_mlp)
        self.item_mlp = copy.deepcopy(base.item_mlp)
        # Карточка раньше состояла из [ID | жанры]. Оставляем веса жанров и смещение.
        first = self.item_mlp[0]
        self.item_mlp[0] = nn.Linear(
            first.in_features - base.item_id.embedding_dim, first.out_features
        ).to(first.weight.device)
        with torch.no_grad():
            self.item_mlp[0].weight.copy_(first.weight[:, base.item_id.embedding_dim :])
            self.item_mlp[0].bias.copy_(first.bias)

    def item(self, ids, genres):
        return F.normalize(self.item_mlp(genres), dim=-1)


class AttentionQuery(TwoTower):
    """Каждый просмотр получает свой вес. Без позиций перестановка не меняет сумму."""

    def __init__(self, base):
        dim = base.history_id.embedding_dim
        n_items = base.item_id.num_embeddings - 1
        n_genres = base.item_mlp[0].in_features - dim
        super().__init__(n_items, n_genres, dim, base.id_dropout)
        self.load_state_dict(base.state_dict())
        self.gate = nn.Linear(dim, 1, bias=False)
        # Пока все оценки равны, softmax даёт обычное среднее по просмотрам.
        nn.init.zeros_(self.gate.weight)

    def weights(self, history):
        valid = history.ne(0)
        scores = self.gate(self.history_id(history)).squeeze(-1)
        # Для полностью пустой истории занулим все веса, не делая softmax по −∞.
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        return scores.softmax(dim=-1) * valid

    def query(self, history):
        weights = self.weights(history).unsqueeze(-1)
        pooled = (weights * self.history_id(history)).sum(dim=1)
        return F.normalize(self.query_mlp(pooled), dim=-1)


# %% Поправка logQ и повтор батчей
def inclusion_probability(p, batch_size):
    """Шанс встретить фильм хотя бы раз при независимом выборе строк.

    p — доля фильма среди таргетов. При перемешивании без возвращения это приближение.
    """
    # Устойчивая форма 1 - (1 - p) ** batch_size, в том числе для редких таргетов.
    return -torch.expm1(batch_size * torch.log1p(-p))


def inclusion_table(histories, n_items, batch_size):
    """Для каждого размера батча храним ln Q по внутреннему коду фильма."""
    # Первые просмотры пользователя могут входить в историю, но у них самих нет прошлого.
    eligible = histories.eligible
    device = histories.codes.device
    target_counts = np.bincount(histories.codes[eligible].cpu().numpy(), minlength=n_items + 1)
    target_p = torch.as_tensor(target_counts / len(eligible), device=device)
    sizes = {batch_size, len(eligible) % batch_size} - {0}
    log_q = {k: inclusion_probability(target_p, k).clamp_min(1e-12).log().float() for k in sizes}
    assert target_counts[0] == 0 and target_counts.sum() == len(eligible)
    return log_q


def _epoch_order(all_rows, schedule, epoch, replay):
    """Снимок нужен после перемешивания и до первого вызова правой башни."""
    device = all_rows.device
    if replay:
        order, dropout_state = schedule[epoch - 1]
        if device.type == "cuda":
            torch.cuda.set_rng_state(dropout_state, device)
        else:
            torch.set_rng_state(dropout_state)
        return order.to(device)

    order = torch.randperm(len(all_rows), device=device)
    if device.type == "cuda":
        dropout_state = torch.cuda.get_rng_state(device)
    else:
        dropout_state = torch.get_rng_state()
    schedule.append((order.to(device="cpu", dtype=torch.int32), dropout_state))
    return order


# %% От просмотров KION к историям
DATA_URL = (
    "https://raw.githubusercontent.com/irsafilo/KION_DATASET/"
    "f69775be31fa5779907cf0a92ddedb70037fb5ae/data_en.zip"
)
DATA_SHA256 = "fddc5b2215bfff49bcfa21e464441f1fc6dc30f8f4afe41d3f23bf3fc45f3542"


def load_kion(path=Path("data/data_en.zip")):
    """Читаем локальную выгрузку KION. Если её нет, скачиваем проверенную версию."""
    if not path.exists():
        shared = Path("../transformer_candidates/data/data_en.zip")
        if shared.exists():
            path = shared
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                download = Path(tmp.name)
            try:
                urlretrieve(DATA_URL, download)
                if hashlib.sha256(download.read_bytes()).hexdigest() != DATA_SHA256:
                    raise ValueError("Контрольная сумма скачанного архива не совпала.")
                download.replace(path)
            finally:
                download.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA256
    with ZipFile(path) as archive:
        with archive.open("data_en/interactions.csv") as f:
            events = pd.read_csv(
                f,
                usecols=["user_id", "item_id", "last_watch_dt"],
                parse_dates=["last_watch_dt"],
                dtype={"user_id": "int32", "item_id": "int32"},
            )
        with archive.open("data_en/items_en.csv") as f:
            items = pd.read_csv(f, usecols=["item_id", "title", "genres"]).set_index("item_id")
    assert len(events) == 5_476_251 and items.index.is_unique
    assert not events.duplicated(["user_id", "item_id"]).any()
    return events, items


def time_split(events, cutoff, end):
    """Обучение строго до cutoff. Для оценки берём [cutoff, end) и известные ID."""
    train = events.loc[events.last_watch_dt < cutoff].sort_values(
        ["user_id", "last_watch_dt"], kind="stable", ignore_index=True
    )
    week = events.loc[events.last_watch_dt.between(cutoff, end, inclusive="left")].copy()
    vocab = pd.Index(np.sort(train.item_id.unique()), name="item_id")
    is_known_user = week.user_id.isin(train.user_id.unique())
    is_new_item = ~week.item_id.isin(vocab)
    truth = week.loc[is_known_user & ~is_new_item, ["user_id", "item_id"]].copy()
    # В исходнике одна запись на пару user_id/item_id. Пары из truth не встречались в train.
    cold = {
        "raw_week_pairs": len(week),
        "raw_new_item_pairs": int(is_new_item.sum()),
        "raw_new_item_ids": int(week.loc[is_new_item, "item_id"].nunique()),
        "warm_user_new_item_pairs": int((is_new_item & is_known_user).sum()),
        "eligible_pairs": len(truth),
    }
    return train, week, vocab, truth, is_new_item, cold


def parse_genres(value):
    if pd.isna(value):
        return []
    return sorted({g.strip().lower() for g in str(value).split(",") if g.strip()})


def encode_catalog(train, week, items, vocab, is_new_item):
    """Строка 0 пустая. В остальных строках ставим единицы во всех жанрах фильма."""
    catalog = items.reindex(vocab)[["title", "genres"]].copy()
    catalog["title"] = catalog.title.fillna(catalog.index.to_series().astype(str))
    catalog["genres"] = catalog.genres.fillna("")
    genre_lists = catalog.genres.map(parse_genres)
    genre_names = sorted({g for groups in genre_lists for g in groups})
    genre_index = {g: j for j, g in enumerate(genre_names)}
    features = np.zeros((len(vocab) + 1, len(genre_names)), dtype="float32")
    for item_code, groups in enumerate(genre_lists, start=1):
        for g in groups:
            features[item_code, genre_index[g]] = 1
    catalog["code"] = np.arange(1, len(vocab) + 1)
    catalog["train_count"] = train.item_id.value_counts().reindex(vocab)
    catalog = catalog.reset_index()[["code", "item_id", "title", "genres", "train_count"]]
    cold_items = []
    for external_id in sorted(week.loc[is_new_item, "item_id"].unique()):
        row = items.reindex([external_id]).iloc[0]
        groups = parse_genres(row.genres)
        cold_items.append(
            {
                "item_id": int(external_id),
                "title": str(row.title) if pd.notna(row.title) else str(external_id),
                "genres": ", ".join(groups),
                "genre_codes": [genre_index[g] for g in groups if g in genre_index],
            }
        )
    return catalog, genre_names, features, cold_items


@dataclass
class Histories:
    """Все просмотры лежат в одном массиве codes, по пользователю и дате.

    user_starts и day_starts указывают на начало истории и начало дня таргета.
    В eligible входят строки, у которых есть хотя бы один более ранний день.
    """

    codes: torch.Tensor
    day_starts: torch.Tensor
    user_starts: torch.Tensor
    offsets: torch.Tensor
    eligible: np.ndarray
    new_user: np.ndarray

    def before(self, starts, ends):
        """Последние L кодов каждого пользователя из [start, end), с нулями слева."""
        # При L = 4 и end = 7 проверяем позиции 3, 4, 5, 6.
        # Если история началась с 5, позиции 3 и 4 относятся к другому человеку.
        positions = ends[:, None] + self.offsets
        in_history = positions >= starts[:, None]
        codes = self.codes[positions.clamp_min(0)]
        return torch.where(in_history, codes, 0).long()


def build_histories(train, vocab, length, device):
    """На входе результат time_split. Все таргеты одного дня получают одну историю."""
    item_codes = vocab.get_indexer(train.item_id).astype("int32") + 1
    user_ids = train.user_id.to_numpy()
    dates = train.last_watch_dt.to_numpy()
    row_ids = np.arange(len(train), dtype="int32")
    new_user = np.r_[True, user_ids[1:] != user_ids[:-1]]
    new_day = new_user | np.r_[False, dates[1:] != dates[:-1]]
    # Протягиваем номер первой строки до следующей границы пользователя или дня.
    start_user = np.maximum.accumulate(np.where(new_user, row_ids, 0))
    start_day = np.maximum.accumulate(np.where(new_day, row_ids, 0))
    eligible = np.flatnonzero(start_day > start_user).astype("int32")
    assert (dates[start_day[eligible] - 1] < dates[eligible]).all()
    assert (user_ids[start_day[eligible] - 1] == user_ids[eligible]).all()

    codes = torch.as_tensor(item_codes, device=device)
    day_starts = torch.as_tensor(start_day, device=device)
    user_starts = torch.as_tensor(start_user, device=device)
    offsets = torch.arange(-length, 0, device=device)
    return Histories(codes, day_starts, user_starts, offsets, eligible, new_user)


# %% Выдача и метрики за неделю
@dataclass
class Holdout:
    """seen — что скрыть, gt — что пользователь посмотрел на контрольной неделе."""

    users: pd.Index
    starts: torch.Tensor
    ends: torch.Tensor
    seen: csr_matrix
    gt: csr_matrix
    denominator: np.ndarray


def build_holdout(train, truth, vocab, histories):
    """У каждой строки есть прошлое и хотя бы один таргет из обучающего каталога."""
    device = histories.codes.device
    new_user = histories.new_user
    user_ids = train.user_id.to_numpy()
    item_codes = histories.codes.cpu().numpy()
    boundaries = np.flatnonzero(new_user)
    train_users = pd.Index(user_ids[boundaries])
    ends = np.r_[boundaries[1:], len(train)]
    test_users = pd.Index(np.sort(truth.user_id.unique()))
    idx = train_users.get_indexer(test_users)
    assert (idx >= 0).all()
    test_starts = torch.as_tensor(boundaries[idx], device=device)
    test_ends = torch.as_tensor(ends[idx], device=device)
    eval_row = test_users.get_indexer(train.user_id)
    keep = eval_row >= 0
    # Для фильтра берём всё известное прошлое, даже за пределами окна из 20 фильмов.
    # Столбцы каталога начинаются с 0, а коды в истории — с 1.
    seen = csr_matrix(
        (np.ones(int(keep.sum()), dtype=bool), (eval_row[keep], item_codes[keep] - 1)),
        shape=(len(test_users), len(vocab)),
    )
    gt = csr_matrix(
        (
            np.ones(len(truth), dtype=bool),
            (test_users.get_indexer(truth.user_id), vocab.get_indexer(truth.item_id)),
        ),
        shape=seen.shape,
    )
    assert seen.multiply(gt).nnz == 0 and gt.nnz == len(truth)
    denominator = np.diff(gt.indptr)
    assert (denominator > 0).all()
    return Holdout(test_users, test_starts, test_ends, seen, gt, denominator)


@torch.inference_mode()
def catalog_vectors(network, genres):
    """Векторы правой башни можно вычислить заранее. Код k лежит в строке k − 1."""
    ids = torch.arange(1, len(genres), device=genres.device)
    return torch.cat([network.item(chunk, genres[chunk]) for chunk in ids.split(2048)])


@torch.inference_mode()
def evaluate(stage, histories, holdout, popularity, network=None, vectors=None, k=10):
    """Считаем top-k по всему каталогу. Без сети сортируем по популярности.

    Recall, HitRate и AP усредняем по людям. Для покрытия считаем разные фильмы.
    """
    device = popularity.device
    seen, gt = holdout.seen, holdout.gt
    denominator = holdout.denominator
    suggested = np.zeros(len(popularity), dtype=bool)
    sums = np.zeros(3)
    for start in range(0, len(holdout.users), 256):
        stop = min(start + 256, len(holdout.users))
        if network is None:
            scores = popularity.expand(stop - start, -1).clone()
        else:
            history = histories.before(holdout.starts[start:stop], holdout.ends[start:stop])
            # При выдаче сравниваем косинусы. Поправка logQ нужна только в обучении.
            scores = network.query(history) @ vectors.T
        users, films = seen[start:stop].nonzero()
        scores[
            torch.as_tensor(users, device=device), torch.as_tensor(films, device=device)
        ] = -torch.inf
        # При равных оценках устойчивая сортировка сохраняет исходный порядок кодов.
        recs = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
        assert torch.isfinite(scores.gather(1, recs)).all()
        recs = recs.cpu().numpy()
        suggested[recs] = True
        hits = np.take_along_axis(gt[start:stop].toarray(), recs, axis=1)
        hits_count = hits.sum(axis=1)
        # На каждом попадании учитываем точность до этой позиции включительно.
        ranks = np.arange(1, k + 1)
        precision = hits.cumsum(axis=1) / ranks
        ap = (hits * precision).sum(axis=1) / denominator[start:stop]
        sums += [
            np.sum(hits_count / denominator[start:stop]),
            np.count_nonzero(hits_count),
            ap.sum(),
        ]
    recall, hitrate, mean_ap = sums / len(holdout.users)
    return {
        "model": stage,
        f"Recall@{k}": float(recall),
        f"HitRate@{k}": float(hitrate),
        f"MAP@{k}": float(mean_ap),
        "coverage": float(suggested.mean()),
        "distinct_items": int(suggested.sum()),
    }


# %% Примеры для ноутбука
def show_timeline(train, catalog, histories, length):
    eligible = histories.eligible
    item_codes = histories.codes.cpu().numpy()
    start_user, start_day = (
        histories.user_starts.cpu().numpy(),
        histories.day_starts.cpu().numpy(),
    )
    i = eligible[len(eligible) // 2]
    h = (
        histories.before(histories.user_starts[[int(i)]], histories.day_starts[[int(i)]])[0]
        .cpu()
        .numpy()
    )
    # Та же граница, что при построении h: берём строки этого пользователя строго до дня таргета.
    left = max(start_user[i], start_day[i] - length)
    history_rows = list(range(left, start_day[i]))
    example_rows = history_rows + [int(i)]
    timeline = pd.DataFrame(
        {
            "Дата": train.last_watch_dt.iloc[example_rows].dt.strftime("%Y-%m-%d").to_numpy(),
            "Фильм": catalog.title.iloc[item_codes[example_rows] - 1].to_numpy(),
            "Роль": ["История"] * len(history_rows) + ["Таргет"],
        }
    )
    np.testing.assert_array_equal(item_codes[history_rows], h[h > 0])
    return timeline


def batch_table(catalog, histories, target_codes, labels):
    return pd.DataFrame(
        {
            "Последние фильмы до даты таргета": [
                " → ".join(catalog.title.iloc[h[h > 0][-3:] - 1].tolist()) for h in histories
            ],
            "Фильм-таргет": catalog.title.iloc[target_codes - 1].tolist(),
            "Столбец таргета": labels.tolist(),
        },
        index=pd.RangeIndex(1, len(labels) + 1, name="Строка"),
    )


def sample_histories(holdout, histories, seed):
    sample_rows = np.sort(
        np.random.default_rng(seed).choice(len(holdout.users), size=256, replace=False)
    )
    sample_idx = torch.as_tensor(sample_rows, device=histories.codes.device)
    history_sample = histories.before(holdout.starts[sample_idx], holdout.ends[sample_idx])
    examples = []
    for r, h in zip(sample_rows, history_sample.cpu().numpy()):
        examples.append(
            {
                "user_id": int(holdout.users[r]),
                "history": h[h > 0].tolist(),
                "seen": (holdout.seen[r].indices + 1).tolist(),
                "targets": (holdout.gt[r].indices + 1).tolist(),
            }
        )
    return examples, history_sample


def check_variant_examples(
    examples,
    history_sample,
    variants,
    model,
    catalog,
    features,
    genre_names,
    genre_tensor,
):
    device = genre_tensor.device
    example_idx = next(i for i, ex in enumerate(examples) if len(set(ex["history"])) >= 2)
    example = examples[example_idx]
    history = history_sample[example_idx : example_idx + 1]
    attention = variants["attention_hybrid"]
    attention.eval()
    with torch.inference_mode():
        padded = F.pad(history, (1, 0), value=0)
        weights = attention.weights(padded)
        valid = padded.ne(0)
        torch.testing.assert_close(weights.sum(1), torch.ones(1, device=device))
        assert (weights[~valid] == 0).all() and (weights[valid] > 0).all()
        assert weights[valid].max() - weights[valid].min() > 1e-6
        torch.testing.assert_close(
            attention.query(history),
            attention.query(padded.flip(1)),
            atol=2e-6,
            rtol=2e-5,
        )
        valid_weights = weights[valid].tolist()
    attention_example = {
        "user_id": example["user_id"],
        "history": example["history"],
        "weights": valid_weights,
    }
    by_profile = {}
    seen_codes = set(example["seen"])
    for row in catalog.sort_values(["train_count", "code"], ascending=[False, True]).itertuples():
        if row.code in seen_codes:
            continue
        profile = tuple(np.flatnonzero(features[row.code]))
        if profile and profile in by_profile:
            pair = [by_profile[profile], row.code]
            break
        by_profile[profile] = row.code
    assert pair[0] != pair[1] and np.array_equal(features[pair[0]], features[pair[1]])
    pair_tensor = torch.tensor(pair, device=device)
    pair_scores = {}
    with torch.inference_mode():
        for key, net in [
            ("mean_genres", variants["mean_genres"]),
            ("mean_hybrid", model),
        ]:
            pair_vectors = net.item(pair_tensor, genre_tensor[pair_tensor])
            scores = (net.query(history) @ pair_vectors.T)[0]
            pair_scores[key] = scores.tolist()
            if key == "mean_genres":
                torch.testing.assert_close(pair_vectors[0], pair_vectors[1])
                torch.testing.assert_close(scores[0], scores[1])
            else:
                assert not torch.allclose(pair_vectors[0], pair_vectors[1])
    pair_catalog = catalog.iloc[np.array(pair) - 1]
    same_genres_example = {
        "user_id": example["user_id"],
        "codes": pair,
        "item_ids": pair_catalog.item_id.tolist(),
        "titles": pair_catalog.title.tolist(),
        "genres": [genre_names[j] for j in profile],
        "scores": pair_scores,
    }
    return attention_example, same_genres_example


def training_diagram(queries, candidates, labels, history_length, genre_count, temperature):
    """Показываем формы тензоров и выбор таргета для маленького батча без logQ."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    rows, dim = queries.shape
    films = len(candidates)
    logits = queries @ candidates.T / temperature
    target_share = logits.softmax(dim=1).gather(1, labels[:, None]).flatten()
    losses = F.cross_entropy(logits, labels, reduction="none")
    fig, ax = plt.subplots(figsize=(11.6, 6.25), dpi=125)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 12), ylim=(0, 6.4))
    ax.axis("off")
    green, blue, purple, gold = "#E9F6EE", "#EAF1FD", "#F2EDFC", "#FFF3DD"

    def box(x, y, w, color, title, detail):
        edge = {green: "#50866E", blue: "#567BA7", purple: "#8975AD", gold: "#BA8126"}
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - 0.43),
                w,
                0.86,
                boxstyle="round,pad=0.02,rounding_size=0.07",
                facecolor=color,
                edgecolor=edge[color],
                linewidth=1.2,
            )
        )
        ax.text(
            x,
            y + 0.14,
            title,
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color="#163052",
        )
        ax.text(x, y - 0.17, detail, ha="center", va="center", fontsize=11.4, color="#263F58")

    def arrow(x, y, end_x, end_y):
        ax.annotate(
            "",
            xy=(end_x, end_y),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="-|>", color="#566E81", lw=1.4),
        )

    box(
        3,
        5.85,
        5.5,
        green,
        f"История  ·  {rows} × {history_length}",
        "Дополняем нулями слева. День таргета не берём.",
    )
    box(
        9,
        5.85,
        5.5,
        green,
        f"Фильмы  ·  {films} разных ID",
        f"Для каждого фильма берём ID и {genre_count} флагов жанра.",
    )
    box(
        3,
        4.59,
        5.5,
        blue,
        "query()  ·  среднее без PAD",
        f"history_id  →  среднее  →  сеть  →  Q  [{rows} × {dim}]",
    )
    box(
        9,
        4.59,
        5.5,
        blue,
        "item()  ·  ID и жанры",
        f"item_id  +  жанры  →  сеть  →  V  [{films} × {dim}]",
    )
    for x in (3, 9):
        arrow(x, 5.39, x, 5.06)
        arrow(x, 4.13, x, 3.80)
    box(
        6,
        3.31,
        9.5,
        purple,
        f"batch_scores()  ·  матрица {rows} × {films}",
        f"Q @ V.T  →  делим на {temperature:g}  →  получаем логиты",
    )
    arrow(6, 2.85, 6, 2.5)
    ax.text(
        6,
        2.25,
        "В каждой строке берём долю из столбца таргета",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        color="#163052",
    )
    for i, (column, share, loss) in enumerate(zip(labels, target_share, losses)):
        x = 6 + (i - (rows - 1) / 2) * (11.7 / rows)
        box(
            x,
            1.48,
            11.1 / rows,
            gold,
            f"Строка {i + 1}  ·  столбец {int(column)}",
            f"−ln({share.item():.3f}) ≈ {loss.item():.3f}",
        )
        arrow(x, 1.02, x, 0.67)
    ax.text(
        6,
        0.35,
        f"Средний лосс  ≈  {losses.mean().item():.3f}     "
        "→     backward()     →     обновляем обе башни",
        ha="center",
        va="center",
        fontsize=14,
        weight="bold",
        color="#163052",
    )
    return fig
