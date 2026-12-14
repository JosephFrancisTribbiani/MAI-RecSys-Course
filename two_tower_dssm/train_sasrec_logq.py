"""Две башни на KION. Заменяем среднее по истории на последний выход SASRec."""

import argparse
import hashlib
import io
import json
import math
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
    inclusion_table,
    load_kion,
    train_network,
)
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    """Две головы attention. У каждой позиции есть доступ только к прошлому и к себе."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, x, allowed, valid):
        batch, length, dim = x.shape
        projected = self.qkv(self.norm(x)).view(batch, length, 3, 2, dim // 2)
        q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.out(context.transpose(1, 2).reshape(batch, length, dim))
        return (x + self.ffn(x)) * valid


class SASRecTower(TwoTower):
    """SASRec в левой башне. Проекции, таблицы ID и правая башня как в TwoTower."""

    def __init__(self, n_items, n_genres, dimension, id_dropout, length):
        super().__init__(n_items, n_genres, dimension, id_dropout)
        self.position = nn.Parameter(torch.empty(length, dimension))
        nn.init.normal_(self.position, std=0.1)
        self.blocks = nn.ModuleList([CausalBlock(dimension) for _ in range(2)])
        self.norm = nn.LayerNorm(dimension)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).tril())
        self.register_buffer("diagonal", torch.eye(length, dtype=torch.bool))

    def encode(self, history):
        valid = history.ne(0)
        # В SDPA True разрешает внимание. PAD видит только себя, его выход обнуляем.
        allowed = (self.causal & valid[:, None, None, :]) | self.diagonal
        valid = valid.unsqueeze(-1)
        x = (self.history_id(history) + self.position) * valid
        for block in self.blocks:
            x = block(x, allowed, valid)
        return self.norm(x) * valid

    def query(self, history):
        # Окно дополнено нулями слева. Последняя позиция — реальный просмотр.
        last = self.encode(history)[:, -1]
        return F.normalize(self.query_mlp(last), dim=-1)


def build_model(config, n_items, n_genres):
    return SASRecTower(
        n_items, n_genres, config["dimension"], config["id_dropout"], config["history_length"]
    )


def train(data, artifacts, output, device):
    baseline = artifacts / "dssm_logq6_inference.npz"
    with np.load(baseline, allow_pickle=False) as archive:
        ref = json.loads(archive["manifest"].item())
    with ZipFile(artifacts / "dssm_kion.zip") as archive:
        base = json.loads(archive.read("manifest.json"))
        for key in ["catalog.csv", "genre_features.npy"]:
            assert hashlib.sha256(archive.read(key)).hexdigest() == base["sha256"][key]
        vocab = pd.Index(pd.read_csv(archive.open("catalog.csv")).item_id)
        values = np.load(io.BytesIO(archive.read("genre_features.npy")), allow_pickle=False)
    assert ref["model"] == "mean_hybrid_logq6"
    assert base["dataset_sha256"] == ref["dataset_sha256"] == DATA_SHA256
    assert ref["catalog_sha256"] == base["sha256"]["catalog.csv"]
    cfg = {**base["config"], "epochs": 6}
    assert cfg == ref["config"]
    torch.set_num_threads(6)
    events, _ = load_kion(data)
    past = events[events.last_watch_dt < pd.Timestamp(base["cutoff"])].sort_values(
        ["user_id", "last_watch_dt"], kind="stable", ignore_index=True
    )
    np.testing.assert_array_equal(vocab, np.sort(past.item_id.unique()))
    histories = build_histories(past, vocab, cfg["history_length"], device)
    assert len(histories.eligible) == ref["training_rows"] == base["eligible_transitions"]
    genres = torch.as_tensor(values, device=device)

    # Инициализируем общие слои точно так же, как при обучении с усреднением.
    torch.manual_seed(cfg["seed"])
    control = TwoTower(len(vocab), genres.shape[1], cfg["dimension"], cfg["id_dropout"])
    assert hashlib.sha256(state_bytes(control)).hexdigest() == ref["initial_weights_sha256"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["seed"])
        model = build_model(cfg, len(vocab), genres.shape[1])
    for name, value in control.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
    model = model.to(device)
    schedule = []
    orders = []

    def verify_order(network, epoch, loss, steps):
        assert math.isfinite(loss)
        orders.append(array_sha(schedule[-1][0].numpy()))
        assert orders[-1] == ref["order_sha256"][epoch - 1], "Порядок примеров изменился"

    print(
        "Обучающих пар:",
        len(histories.eligible),
        "параметров:",
        sum(p.numel() for p in model.parameters()),
    )
    log, steps, seconds = train_network(
        model,
        histories,
        genres,
        schedule,
        epochs=6,
        batch_size=cfg["batch_size"],
        temperature=cfg["temperature"],
        lr=cfg["lr"],
        log_q_by_size=inclusion_table(histories, len(vocab), cfg["batch_size"]),
        after_epoch=verify_order,
    )
    assert steps == ref["steps"] and orders == ref["order_sha256"]
    metadata = dict(
        model="sasrec_history_logq6",
        config=cfg,
        blocks=2,
        heads=2,
        dataset_sha256=DATA_SHA256,
        catalog_sha256=ref["catalog_sha256"],
        encoder_dropout=0,
        training_rows=len(histories.eligible),
        steps=steps,
        order_sha256=orders,
        epochs=log,
        training_seconds=seconds,
        reference_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        reference_parameters=sum(p.numel() for p in control.parameters()),
        parameters=sum(p.numel() for p in model.parameters()),
        torch_version=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    arrays = {key: t.detach().cpu().numpy() for key, t in model.state_dict().items()}
    np.savez_compressed(output, manifest=json.dumps(metadata), **arrays)
    print("Сохранено:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/data_en.zip"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sasrec_logq6.npz"))
    args = parser.parse_args()
    train(args.data, args.artifacts, args.output, torch.device("cuda"))
