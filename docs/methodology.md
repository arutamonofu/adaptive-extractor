# Методология организации и ведения R&D-проекта

Инженерный стандарт **Adaptive Extractor**, основанный на принципах **Cookiecutter Data Science v2**, **Docs-as-Code** и **Lightweight ADR**. Цель регламента — поддерживать порядок и воспроизводимость при быстрых исследовательских итерациях.

---

## 1. Карта репозитория и граница `Git` vs `Local`

Корень проекта содержит **7 директорий** с чёткой зоной ответственности:

| Каталог | Статус в Git | Назначение и границы |
| :--- | :---: | :--- |
| `src/ae/` | Tracked | Исходный код пакета (доменно-независимое ядро; доменная логика только в плагинах `domain_validators/` и `domain_tools/`). |
| `tests/` | Tracked | Unit-, integration- и e2e-тесты. |
| `config/` | Tracked | Конфигурация стадий (`*.yaml`) и схема/инструкция текущей задачи. |
| `scripts/` | Tracked | Вспомогательные утилиты, работа с CSV и патчи DSPy. |
| `docs/` | Tracked | Документация проекта: `architecture.md`, `guide.md`, `methodology.md`, `journal.md`, `literature.md`. |
| `research/` | Git + Local | Исследовательский блок: центр экспериментов и GT-аудитов (`experiments/`), ноутбуки (`notebooks/`) и PDF-библиотека (`references/`, локально). Тяжёлые логи (`_runtime/`, `logs/`, `raw/`) исключены в `.gitignore`. |
| `data/` | Gitignored | Dataset-центричные корпуса и артефакты: `datasets/<dataset>/`, `interim/<dataset>/`, `processed/<dataset>/`. |

> [!IMPORTANT]
> **Правило чистого корня:** в корне репозитория запрещено создавать временные CSV, `temp/`, `backups/`, лог-файлы и дампы БД. Повседневные логи и MLflow пишутся в буфер `research/experiments/_runtime/`, а оформленные эксперименты — в `research/experiments/YYYY-MM-DD_<slug>/`.

---

## 2. Единый жизненный цикл эксперимента (`research/experiments/`)

Каждый значимый эксперимент хранится в самодостаточной папке `research/experiments/YYYY-MM-DD_<slug>/` с разделением лёгких итогов (в Git) и тяжёлых сырых дампов (в `.gitignore`):

```text
research/experiments/
├── README.md                      # [Git] Хронологический реестр всех завершённых экспериментов
├── gt_audits/                     # [Git] Унифицированные аудиты расхождений GT (README.md, <domain>.csv)
├── _runtime/                      # [Gitignored] Буфер текущих запусков: logs/llm/ и mlflow.db
└── YYYY-MM-DD_<slug>/             # Карточка завершённого эксперимента
    ├── report.md                  # [Git] Краткий отчёт: что проверяли, результаты, выводы
    ├── metrics.json               # [Git] Сводные машиночитаемые метрики
    ├── tracks/                    # [Git, опц.] Исходные metrics.json подтреков (для многотрековых серий)
    ├── config_snapshot/           # [Git] Точные копии конфигов и сплитов прогона
    ├── result/                    # [Git] Итоговые generated_instruction.txt и generated_schema.yaml
    ├── logs/                      # [Gitignored] Полные JSON/JSONL логи LLM этого прогона
    └── raw/                       # [Gitignored] Сырые фазы оптимизации, ноутбуки и сверки CSV
```

**Порядок работы с экспериментом:**
1. Повседневные запуски пишут логи в `research/experiments/_runtime/logs/llm/` и метрики в `research/experiments/_runtime/mlflow.db`.
2. Удачные и значимые прогоны переносятся в `research/experiments/YYYY-MM-DD_<slug>/` с фиксацией `metrics.json`, `config_snapshot/`, `result/` и отчёта `report.md`; брошенные запуски из `_runtime/` удаляются.
3. После сохранения карточки эксперимента рабочую папку `data/interim/<dataset>/semantic_optimization/` можно безопасно очищать.

### Шаблон `research/experiments/YYYY-MM-DD_<slug>/report.md`

```markdown
# Эксперимент: <краткое название> (YYYY-MM-DD)

- **Статус:** Завершён / В работе / Отброшен
- **Коммит / ветка:** `<git_hash>`
- **Задача и сплит:** `<schema_name>`, train (N) / val (M) / test (K)
- **Цель / гипотеза:** <что проверяем и почему>

## Ключевые метрики
| Вариант | Micro-F1 | Macro-F1 | Время / Токены | Примечание |
| :--- | :---: | :---: | :---: | :--- |
| Baseline | ... | ... | ... | ... |
| Эксперимент | ... | ... | ... | ... |

## Выводы и следующие шаги
- <главные находки, обнаруженные дефекты, решения по данным и промпту>
```

---

## 3. Фиксация архитектурных решений (ADR)

Мелкие багфиксы не требуют отдельных записей. Новые **Architecture Decision Records** добавляются в [`docs/journal.md`](journal.md) под следующим номером `ADR-NNN`, когда решение меняет границы модулей, графы LangGraph, форматы данных, контракты API/CLI или технологический стек.

### Шаблон ADR (внутри `docs/journal.md`)

```markdown
### ADR-NNN. <Краткая формулировка решения> (YYYY-MM-DD, Статус: Принято)
- **Контекст:** <какая проблема или ограничение возникли>
- **Решение:** <что именно выбрано и реализовано>
- **Последствия:** <плюсы, компромиссы и затронутые модули>
```

---

## 4. Git-дисциплина и Definition of Done

- **Префиксы коммитов:** `feat:`, `fix:`, `refactor:`, `exp:`, `docs:`, `chore:`. Крупные рефакторинги ядра и ручные правки датасетов разделяются на отдельные коммиты.
- **Definition of Done перед коммитом:**
  1. Пройдены модульные и оффлайн E2E-тесты (`PATH="/home/arutamonofu/.local/bin:$PATH" pytest tests/unit -q`, включая `tests/unit/e2e_offline/` Tiers 1–5) и линтер (`ruff check src tests`).
  2. Изменены CLI-флаг, переменная `.env` или параметр YAML → обновлена таблица в [`docs/guide.md`](guide.md).
  3. Изменены граф, узел или контракт оценки/хранилища → обновлено описание в [`docs/architecture.md`](architecture.md).
  4. Проверено отсутствие битых относительных ссылок в `README.md`, `docs/` и `research/experiments/`.

---

## 5. Научная методология экспериментов и выбора моделей

Математическая и статистическая часть проектирования экспериментов зафиксирована в ноутбуках [`research/notebooks/`](../research/notebooks) и опирается на пять протоколов.

### 5.1. Критерии выбора моделей (`Teacher` и `Student`)

Модели разделяются по функциональным ролям и отбираются по независимым бенчмаркам (Artificial Analysis, OpenRouter):

| Роль | Назначение в системе | Ключевые критерии и бенчмарки | Актуальный выбор |
| :--- | :--- | :--- | :--- |
| **Teacher LLM** *(анализ и синтез правил)* | Контрастивный анализ GT, дедукция правил и генерация инструкций | Глубина рассуждений (GPQA Diamond, CritPt), понимание кода и схем (SciCode, LiveCodeBench), длинный контекст (AA-LCR), низкие галлюцинации (AA-Omniscience), планирование (GDPval-AA) | `qwen/qwen3.5-397b-a17b` (OpenRouter) |
| **Student LLM** *(массовое извлечение и VLM)* | Выполнение инструкций, вызов тулов, JSON-вывод, OCSR | Следование инструкциям (IFBench), длинный контекст (AA-LCR), фактологическая надёжность (AA-Omniscience), работа с инструментами (τ²-Bench Telecom), базовое reasoning (HLE) | `gemini-3.8-flash` (Google Gemini API; `classify`/`decompose` → `z-ai/glm-5.3-flash`) |
| **SemanticJudge** *(семантическая сверка)* | Разрешение спорных пар в `RecordMatcher` | Скорость, согласие с эталоном (`κ ≥ 0.90`), 0% ложноположительных с валидаторами, независимость от Student/Teacher | `google/gemma-4-31b-it` (OpenRouter, независимый слот `semantic_judge` в `config/core.yaml`) |

Для мультимодальной экстракции структур (OCSR) выбор уровня `thinking_level` (`low`/`medium`, запрет `high` и отказ от семейства `Lite`) обоснован эмпирически в отчёте [`2026-10-29_ocsr_gemini_benchmarks`](../research/experiments/2026-10-29_ocsr_gemini_benchmarks/report.md).

### 5.2. Стратификация выборки и отбор `few-shot`-пула

Реализация: [`sampling_nanozymes.ipynb`](../research/notebooks/sampling_nanozymes.ipynb), [`sampling_benzimidazole.ipynb`](../research/notebooks/sampling_benzimidazole.ipynb), [`sampling_chelate.ipynb`](../research/notebooks/sampling_chelate.ipynb).

1. **Интегральный индекс сложности:** для каждой статьи вычисляются признаки предметной плотности (число строк/экспериментов, разнообразие сущностей) и синтаксической сложности (научная нотация, сложные единицы, таблицы и схемы).
2. **Стратифицированные `val` и `test`:** профили сложности проецируются через UMAP и разбиваются на кластеры (Clusters 0–3), откуда пропорционально отбираются статьи — это гарантирует баланс простых, средних и сложных кейсов.
3. **Пул обучения / `few-shot`:** через метод локтя (*Score Decay*) изолируются наиболее информативные статьи с максимальным разнообразием граничных случаев.

### 5.3. Расчёт объёма выборки и статистический протокол сравнения

Реализация: [`power_analysis.ipynb`](../research/notebooks/power_analysis.ipynb).

- **Парный дизайн и разложение дисперсии:** применяется линейная модель со смешанными эффектами (Linear Mixed-Effects Model): `F1_ij = beta_0 + beta_config + u_i + eps_ij`, где `u_i ~ N(0, sigma_data^2)` — сложность статьи, а `eps_ij ~ N(0, sigma_seed^2)` — стохастический шум генерации между запусками.
- **Пороги мощности:** при `ALPHA = 0.05`, `POWER = 0.80` и минимально детектируемом эффекте `DELTA = 0.03` по F1 число повторных прогонов `R` подбирается так, чтобы доля seed-шума была ниже `SEED_THRESHOLD = 0.10` (10%), после чего вычисляется минимальное число статей `N`.
- **Множественное сравнение пайплайнов** (применено на 4 группах 2-го семестра): непараметрический **критерий Фридмана**, затем попарные **критерии Уилкоксона** с поправкой **Холма — Бонферрони** (`p_Holm < 0.05`).

### 5.4. Расчёт гиперпараметров legacy `MIPROv2` (`num_candidates`, `num_trials`)

> [!NOTE]
> Начиная с `v2`, движком по умолчанию в `ae-optimize-syntactic` является лёгкий контрастивный дистиллятор `ErrorDrivenDistiller` (`--optimizer distill`, 3–5 итераций `Teacher_OK & Student_FAIL` с Pareto-приёмкой). Приведённый ниже расчёт гиперпараметров применяется при выборе legacy-режима `--optimizer mipro`.

Реализация: [`hyperparameters_analysis.ipynb`](../research/notebooks/hyperparameters_analysis.ipynb).

1. **Число функциональных мод (Фаза A):** пул из 47 кандидатов инструкций кодируется эмбеддером `codefuse-ai/F2LLM-4B` и кластеризуется агломеративно (`cosine`, `average`, порог 0.05), выявляя C = 8 функционально различных стратегий.
2. **Точка насыщения (Фаза B, модель собирателя купонов):** по 500 Монте-Карло симуляциям строится кривая открытия кластеров; при пороге предельной полезности 0.10 насыщение наступает при N_instr = 11.
3. **Бюджет Optuna TPE:** размер пространства K = N_instr × N_demo, число триалов задаётся как `T = min(round(K * 0.30), 60)` (~30% покрытия, не более 60 запусков). По этому правилу настроены параметры [`config/syntactic_optimization.yaml`](../config/syntactic_optimization.yaml) (`num_candidates: 9`, `num_trials: 27` при 3 вариантах наборов демонстраций).

### 5.5. Протокол аудита расхождений разметки (`GT Audit` и `Selective HITL`)

При отладке нового домена и на финальном контроле `ae-evaluate` расхождения между экстрактором и эталоном протоколируются в [`research/experiments/gt_audits/`](../research/experiments/gt_audits/README.md) по единой 12-колоночной CSV-схеме (`domain, iteration, split, doc_id, discrepancy_type, field, scope_detail, gt_value, extracted_value, verdict_code, verdict_raw, resolution_and_notes`). Для слепого финального арбитража на `test` используется 3-ступенчатый каскад **`Strict → LLM Judge → Selective HITL`**: `ae-evaluate --export-audit-queue` выгружает слепую очередь кейсов (`judge_no`, выборка `judge_yes_soft`, опционально `unmatched_row`), а `--apply-audit-verdicts` поверх `--report-json` пересчитывает `Audited F1` и `judge_agreement_rate`. Каждый кейс по исходному PDF получает одно из четырёх решений:
1. **`gt_error` / `gt_corrected`** — ошибка ручной разметки (артефакт автозаполнения, перепутанная строка/штамм, нецелевой прекурсор) → исправляется в GT.
2. **`extractor_error`** — пропуск, галлюцинация или нарушение контракта экстрактором → устраняется в промпте, тулах или графе.
3. **`both_valid` / `gt_kept`** — эквивалентные записи (5/6-NH таутомерия бензимидазолов, сокращённое vs раскрытое по сноске название) → закрываются канонизаторами/валидаторами или батчевым `SemanticJudge`.
4. **`visual_missing`** — значение есть только на графике/иллюстрации и недоступно чисто текстовому контуру → маркер для подключения VLM или исключения из текстовых бенчмарков.
