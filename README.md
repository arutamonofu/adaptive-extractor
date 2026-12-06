# Adaptive Extractor

Мультимодальная система извлечения структурированных научных данных из PDF-статей по декларативной YAML-схеме. Система автоматически адаптируется под новый домен на основе эталонной разметки (*Ground Truth*), устраняя необходимость вручную переписывать промпты и обучать специализированные NER/CV-модели.

## Ключевой результат

| Метрика (`benzimidazole_antibiotics`, `val`) | Базовый промпт | Семантическая оптимизация (`n=3`) | Прирост |
| :--- | :---: | :---: | :---: |
| Macro-F1, строгое совпадение | 0.8434 | **0.9803 ± 0.0031** | **+13.69 п.п.** |
| Macro-F1, ручной аудит | — | **1.0000** | — |

## Архитектура конвейера

```mermaid
flowchart LR
    S1["1. Ингестия<br/>ae-ingest"] --> S2["2. Семантическая оптимизация<br/>ae-optimize-semantic"]
    S2 -.-> S4["4. Экстракция<br/>ae-extract"]
    S2 --> S3["3. Синтаксический тюнинг (опц.)<br/>ae-optimize-syntactic"]
    S3 --> S4
```

1. **Ингестия (`ae-ingest`)** — оцифровывает текст PDF в Markdown и заменяет иллюстрации адресными заглушками без лишнего вызова VLM для нерелевантных рисунков, с изоляцией домена через `visual_domain_profile`.
2. **Семантическая оптимизация (`ae-optimize-semantic`)** — итеративно выводит скрытые правила домена и уточняет ограничения схемы по эталонной таблице с подключением эксперта (HITL) на спорных кейсах, защитой от переобучения и батчингом до 64+ колонок.
3. **Синтаксический тюнинг (`ae-optimize-syntactic`, опционально)** — подбирает формулировки и `few-shot`-примеры через байесовский поиск DSPy MIPROv2 под выбранную модель.
4. **Пакетная экстракция (`ae-extract`)** — запускает ReAct-агента, который точечно распознаёт только нужные таблицы, графики и молекулы (`parse_visuals`, RDKit-валидация с OCSR-оракулом и `resolve_iupac_to_smiles`) и формирует валидированный JSON с авто-батчингом и локальным ремонтом полей.
5. **Оценка качества (`ae-evaluate`)** — строит двухметрический отчёт (`Strict` + `Semantic F1`) по сохранённым предсказаниям с парным сопоставлением `(value, unit)` и телеметрией судьи.

## Быстрый запуск

Требуется Python ≥ 3.12 и `uv`. Полная инструкция, настройка `.env` и патчи для DSPy описаны в [docs/guide.md](docs/guide.md).

Рекомендуемый стек: `gemini-3.8-flash` для ингестии, экстракции и `Student`, `qwen/qwen3.5-397b-a17b` (OpenRouter) для семантической оптимизации и `Teacher` — подробнее по модулям в [docs/guide.md](docs/guide.md#рекомендуемый-стек-моделей-по-модулям).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[chemistry,development]"
cp .env.example .env   # Укажите GEMINI_API_KEY и OPENROUTER_API_KEY

ae-ingest --dataset <name>
ae-optimize-semantic run --dataset <name>
ae-extract --agent data/processed/<name>/agents/agent_<timestamp>.json --dataset <name> --split test
ae-evaluate --dataset <name> --split test

# Для py2opsin / JRE 21 добавьте ~/.local/bin в PATH:
PATH="/home/arutamonofu/.local/bin:$PATH" pytest tests/unit -q
```

## Структура проекта

```text
adaptive-extractor/
├── config/          # YAML-конфиги стадий и схема/инструкция текущей задачи
├── src/ae/          # Доменно-независимое ядро и предметные плагины
├── tests/           # Unit-, integration- и оффлайн E2E-тесты (e2e_offline/ Tiers 1–5)
├── scripts/         # CLI-обёртки, патчи DSPy и утилиты работы с GT
├── docs/            # Документация, методология, журнал R&D и литобзор
├── research/        # Эксперименты (experiments/), ноутбуки (notebooks/) и PDF-библиотека (references/)
└── data/            # Локальные датасеты (datasets/) и рабочие данные пайплайна
```

## Документация

- [docs/architecture.md](docs/architecture.md) — устройство подсистем, графов LangGraph, оценки качества и глоссарий.
- [docs/guide.md](docs/guide.md) — установка, CLI, конфигурация YAML, адаптация под новый домен и тесты.
- [docs/methodology.md](docs/methodology.md) — структура R&D, жизненный цикл экспериментов и научная методология.
- [docs/journal.md](docs/journal.md) — рамка `CCQH`, стадии `PoC → MVP → Product`, хронология и решения `ADR-001..010`.
- [docs/literature.md](docs/literature.md) — обзор 24 научных работ, SOTA-сравнения и анализ PDF-инструментов.
- [research/experiments/README.md](research/experiments/README.md) — хронологический реестр экспериментов трёх семестров и аудиты расхождений GT.
