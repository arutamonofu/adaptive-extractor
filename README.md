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
    S2 --> S3["3. Синтаксический тюнинг (опц.)<br/>ae-optimize-syntactic (distill / mipro)"]
    S3 --> S4
```

1. **Ингестия (`ae-ingest`)** — оцифровывает текст PDF в Markdown и заменяет иллюстрации адресными заглушками с мультипровайдерным роутингом (`gemini` + OpenRouter `api` для `classify`/`decompose`), приоритизацией callouts (`priority_tokens`), изоляцией домена через `visual_domain_profile` и селективной визуальной round-trip проверкой **ViCoR** (`visual_roundtrip_mode`) в OCSR.
2. **Семантическая оптимизация (`ae-optimize-semantic`)** — итеративно выводит скрытые правила домена, компилирует поколоночные ограничения в `field.description` при замороженном контракте схемы (**CPSE**), поддерживает разделение режимов `--hitl-mode auto` (0 HITL, без правок GT/`.md`) и `interactive`, защиту от переобучения и батчинг до 64+ колонок.
3. **Синтаксический тюнинг (`ae-optimize-syntactic`, опционально)** — по умолчанию запускает лёгкий error-driven дистиллятор **`ErrorDrivenDistiller`** (`--optimizer distill`: контрастивный diff трасс `Teacher` vs `Student`, изоляция протокола маршрутизации и Pareto-валидация); legacy-режим `DSPy MIPROv2` доступен через `--optimizer mipro`.
4. **Пакетная экстракция (`ae-extract`)** — запускает ReAct-агента, который точечно распознаёт только нужные таблицы, графики и молекулы (`parse_visuals`, RDKit-валидация с OCSR-оракулом и `resolve_iupac_to_smiles`), проверяет детерминированную привязку к источнику (**Source Tracking**, `source_evidence`), поддерживает опциональный режим `Manifest → Bounded Batch` и пишет сквозной биллинг (`cost_usd_total` / `cost_usd_per_doc`) в `run_summary.json`.
5. **Оценка качества (`ae-evaluate`)** — реализует 3-ступенчатый каскад **`Strict → LLM Judge (google/gemma-4-31b-it) → Selective HITL (Audited F1)`** со слепой очередью арбитража (`--export-audit-queue`, `--apply-audit-verdicts`, `--report-json`), парным сопоставлением `(value, unit)` и учётом стоимости судьи.

## Быстрый запуск

Требуется Python ≥ 3.12 и `uv`. Полная инструкция, настройка `.env` и опциональные патчи для legacy-режима `MIPROv2` описаны в [docs/guide.md](docs/guide.md).

Рекомендуемый стек: `gemini-3.8-flash` для базовой ингестии, OCSR/экстракции и `Student`, `z-ai/glm-5.3-flash` (OpenRouter `api`) для вспомогательных стадий `classify` / `decompose`, `google/gemma-4-31b-it` (OpenRouter) для независимого `semantic_judge` и `qwen/qwen3.5-397b-a17b` (OpenRouter) для семантической оптимизации и `Teacher` — подробнее по модулям в [docs/guide.md](docs/guide.md#рекомендуемый-стек-моделей-по-модулям).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[chemistry,development]"
cp .env.example .env   # Укажите GEMINI_API_KEY и OPENROUTER_API_KEY

ae-ingest --dataset <name>
ae-optimize-semantic run --dataset <name> --hitl-mode auto   # или interactive
ae-optimize-syntactic --dataset <name> --optimizer distill  # опционально
ae-extract --agent data/processed/<name>/agents/agent_<timestamp>.json --dataset <name> --split test
ae-evaluate --dataset <name> --split test --output-json eval.json --export-audit-queue audit_queue.json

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
└── data/            # Локальные датасеты (datasets/<dataset>/, interim/<dataset>/, processed/<dataset>/)
```

## Документация

- [docs/architecture.md](docs/architecture.md) — устройство подсистем, графов LangGraph, оценки качества и глоссарий.
- [docs/guide.md](docs/guide.md) — установка, CLI, конфигурация YAML, адаптация под новый домен и тесты.
- [docs/methodology.md](docs/methodology.md) — структура R&D, жизненный цикл экспериментов и научная методология.
- [docs/journal.md](docs/journal.md) — рамка `CCQH`, стадии `PoC → MVP → Product`, хронология и решения `ADR-001..014`.
- [docs/literature.md](docs/literature.md) — обзор 24 научных работ, SOTA-сравнения и анализ PDF-инструментов.
- [research/experiments/README.md](research/experiments/README.md) — хронологический реестр экспериментов трёх семестров и аудиты расхождений GT.
