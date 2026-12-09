# Рекомендательные системы — курс

Материалы курса: лекции, семинары (ноутбуки с заданиями), методички преподавателя.

- `lecture_2/` — лекция «Метрики оценки качества рекомендательных систем»
- `lecture_3/` — лекция «Коллаборативная фильтрация: ALS и EASE»
- `seminar_2/` — семинар: ноутбук-шаблон `seminar_2_metrics.ipynb`, ноутбук с решениями `seminar_2_solutions.ipynb` и методичка `README.md`
- `seminar_3/` — семинар: ноутбук-шаблон `seminar_3.ipynb`, ноутбук с решениями `seminar_3_solutions.ipynb`

- [Последовательные рекомендации](transformer_candidates/README.md) — лекция и семинар по SASRec

## Установка зависимостей

Зависимости управляются через [uv](https://docs.astral.sh/uv/). Нужен Python 3.9+ — при отсутствии uv скачает подходящий интерпретатор сам.

```bash
# создать .venv и установить зависимости из pyproject.toml / uv.lock
uv sync

# активировать окружение
source .venv/bin/activate
```

## Форматирование и линтинг

Код (включая код-ячейки ноутбуков) форматируется [ruff](https://docs.astral.sh/ruff/). Конфигурация — в `pyproject.toml`.

```bash
uv run ruff format .   # форматирование
uv run ruff check .    # линтер (E, W, F, I)
```

Перед коммитом `ruff format --check .` и `ruff check .` должны быть зелёными.
