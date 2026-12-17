# Руководство пользователя и разработчика

Практический справочник: настройка окружения, запуск конвейера (`CLI`), основные параметры `config/*.yaml`, расширение под новый домен, логи, MLflow и тестирование.

### Содержание
- [1. Окружение и патчи DSPy](#1-окружение-и-патчи-dspy)
- [2. Подготовка данных и справочник CLI](#2-подготовка-данных-и-справочник-cli)
- [3. Справочник конфигураций (`config/*.yaml`)](#3-справочник-конфигураций-configyaml)
- [4. Адаптация под новый домен и расширение](#4-адаптация-под-новый-домен-и-расширение)
- [5. Логи, MLflow, скрипты и тесты](#5-логи-mlflow-скрипты-и-тесты)

---

## 1. Окружение и патчи DSPy

### Зависимости

Установка ядра `pip install -e .` подтягивает в том числе `pint`, `pot`, `rapidfuzz` и `simpleeval` (двухметрический matcher и валидаторы количеств, ADR-008). Для химического домена обязателен extra `pip install -e ".[chemistry]"`: `rdkit`, `py2opsin` (IUPAC→SMILES в доменном туле и OCSR-оракуле) и `chembl-structure-pipeline` (проверки структур и InChIKey-канонизация для дедупликации).

### Переменные окружения (`.env`)

Скопируйте [`.env.example`](../.env.example) в `.env` и заполните ключи используемых провайдеров:

```dotenv
# Ключ Google Gemini API (для ae-ingest, parse_visuals и этапов с provider: "gemini")
GEMINI_API_KEY="your-gemini-api-key"

# Ключи OpenAI-совместимых API (для provider: "api")
OPENROUTER_API_KEY="sk-or-v1-your-key"
OPENAI_API_KEY=""
ANTHROPIC_API_KEY=""

# URL серверов Ollama (ТОЛЬКО при provider: "ollama" в YAML)
OLLAMA_STUDENT_BASE_URL="http://localhost:11434"
OLLAMA_TEACHER_BASE_URL="http://localhost:11434"
OLLAMA_EXTRACTION_BASE_URL="http://localhost:11434"
OLLAMA_SEMANTIC_OPTIMIZATION_BASE_URL="http://localhost:11434"
OLLAMA_SEMANTIC_JUDGE_BASE_URL="http://localhost:11434"
OLLAMA_VISUAL_EXTRACTOR_BASE_URL="http://localhost:11434"

# Инфраструктура трекинга и кэширования
MLFLOW_TRACKING_URI="sqlite:///research/experiments/_runtime/mlflow.db"
DSPY_CACHE_DIR=".cache/dspy"
LITELLM_LOCAL_MODEL_COST_MAP=True
```

### Опциональные патчи DSPy (только для legacy `--optimizer mipro`)

По умолчанию `ae-optimize-syntactic` запускает [`ErrorDrivenDistiller`](../src/ae/syntactic_optimization/distiller.py) (`--optimizer distill`), который не требует патчить библиотеку `dspy`. Перед запуском legacy-поиска `DSPy MIPROv2` (`--optimizer mipro`) примените оба патча совместимости:

```bash
python scripts/patch_dspy_mipro_zero_bootstrap.py
python scripts/patch_dspy_none_type.py
```

1. [`scripts/patch_dspy_mipro_zero_bootstrap.py`](../scripts/patch_dspy_mipro_zero_bootstrap.py) — исправляет `ValueError` при `max_bootstrapped_demos=0`, сохраняет заданные константы MIPROv2 и разрешает `GroundedProposer` использовать вручную размеченные примеры.
2. [`scripts/patch_dspy_none_type.py`](../scripts/patch_dspy_none_type.py) — устраняет `TypeError` на динамически собираемых Pydantic-сигнатурах в `dspy/propose/utils.py`.

Повторный запуск безопасен и проверяет статус патчей (`✓ ... already patched`).

---

## 2. Подготовка данных и справочник CLI

Перед запуском убедитесь, что пути в [`config/core.yaml`](../config/core.yaml) согласованы с активным датасетом `data/datasets/<dataset>/` (по умолчанию `paths.dataset: "benzimidazole_antibiotics"`):
1. **PDF-статьи:** каталог `paths.pdf_dir` (по умолчанию `data/datasets/benzimidazole_antibiotics/pdf/`).
2. **Ground Truth CSV** *(для оптимизации)*: файл `paths.ground_truth_file` (по умолчанию `data/datasets/benzimidazole_antibiotics/ground_truth/ground_truth.csv`); колонка идентификатора (`pdf`, `filename`, `source`, `doi` или `document`) должна совпадать со stem-именем PDF.
3. **Разбиение на выборки (`splits.json`):** файл `paths.splits_file` (по умолчанию `data/datasets/benzimidazole_antibiotics/sampling/splits.json`), ключи `train`, `val`, `test`. Порядок ID в `train` сохраняется — первые `initial_docs` статей попадают в Anchor-итерацию.
4. **Схема (`config/schema.yaml`)** и **стартовый промпт (`config/baseline_instruction.txt`)** *(опционально переопределяются внутри `data/datasets/<dataset>/`)*.

### Сводная таблица CLI-команд

Все 5 точек входа объявлены в [`pyproject.toml`](../pyproject.toml) и поддерживают `--config <DIR>` (по умолчанию `config/`), а также переключение активного датасета через `--dataset <NAME>` (читает `data/datasets/<NAME>/`, пишет в `data/interim/<NAME>/` и `data/processed/<NAME>/`) или `--dataset-root <DIR>` (при отсутствии обоих флагов используется датасет `paths.dataset` из [`config/core.yaml`](../config/core.yaml)):

| Команда | Скрипт-обёртка | Основные флаги | Назначение |
| :--- | :--- | :--- | :--- |
| `ae-ingest` | `scripts/ingest.py` | `--config`, `--dataset`, `--dataset-root`, `--overwrite`, `--from-stage`, `--output-dir`, `--split`, `--document-ids`, `--dry-run`, `[paths ...]` | Оцифровка PDF в Markdown с манифестами иллюстраций; `--output-dir` переопределяет `paths.ingestion_dir`. |
| `ae-optimize-semantic run` | — | `--config`, `--dataset`, `--dataset-root`, `--steps`, `--resume`, `--hitl-mode {auto,interactive}`, `--non-interactive`, `--dry-run` | Выведение правил домена, CPSE в `field.description` и уточнение схемы (`--non-interactive` — алиас `--hitl-mode auto`). |
| `ae-optimize-semantic status` | — | `--config`, `--dataset`, `--dataset-root` | Статус артефактов всех фаз семантической оптимизации. |
| `ae-optimize-syntactic` *(опц.)* | `scripts/optimize.py` | `--config`, `--dataset`, `--dataset-root`, `--optimizer {distill,mipro}`, `--run-name`, `--no-mlflow`, `--dry-run` | По умолчанию (`distill`) — контрастивная дистилляция `ErrorDrivenDistiller`; `mipro` — legacy-поиск `DSPy MIPROv2`. |
| `ae-extract` | `scripts/extract.py` | `--agent` *(обяз.)*, `--config`, `--dataset`, `--dataset-root`, `--split`, `--document-ids`, `--dry-run` | Пакетное извлечение (Source Tracking, опц. `Manifest → Bounded Batch`), запись `{doc_id}.json` и биллинга `run_summary.json`. |
| `ae-evaluate` | — | `--config`, `--dataset`, `--dataset-root`, `--extracted-dir`, `--schema`, `--splits-file`, `--split`, `--gt-variant`, `--slice`, `--slices-file`, `--instruction`, `--agent`, `--output-json`, `--output-markdown`, `--no-semantic-judge`, `--allow-cache`, `--no-diagnostics`, `--export-audit-queue`, `--audit-soft-sample-rate`, `--audit-include-unmatched`, `--apply-audit-verdicts`, `--interactive-audit`, `--report-json` | Каскадная оценка `Strict → Judge → Selective HITL`, слепой арбитраж (`Audited F1`), срезы, варианты GT и биллинг судьи (`judge_cost_usd`). |

### Примеры запуска по этапам

#### 1. Ингестия (`ae-ingest`)
```bash
ae-ingest --dry-run
ae-ingest --split train
ae-ingest --document-ids acsomega.2c06142,j.bmcl.2018.03.046

# Допустимые значения --from-stage:
# parse_text, manifest_visuals, segment_and_crop_visuals_elements, segment_and_crop_visuals_atoms, parse_visuals
ae-ingest --from-stage manifest_visuals
```

> [!NOTE]
> Команда `ae-ingest` выполняет только первичный проход (текст, превью страниц и заглушки). Передача `--from-stage segment_and_crop_visuals_elements` или `parse_visuals` сбрасывает кэш отложенного разбора, чтобы при следующем вызове `parse_visuals` иллюстрации пересчитались заново.

#### 2. Семантическая оптимизация (`ae-optimize-semantic`)
```bash
ae-optimize-semantic run --dry-run
ae-optimize-semantic run --hitl-mode interactive
ae-optimize-semantic run --resume --hitl-mode auto   # 0 HITL, без правок GT/.md

# Запуск отдельных шагов (positive, consolidation, negative, generalization):
ae-optimize-semantic run --steps positive,consolidation
ae-optimize-semantic status
```
Результаты сохраняются в `data/interim/<dataset>/semantic_optimization/` (`generated_instruction.txt`, `generated_schema.yaml` с `field.description` от **CPSE**, `expert_rulings.json` в `interactive` или `auto_resolutions.json` в `auto`, `ground_truth_corrected.csv`, `iterations/` с `iteration_metrics.json`, включающим `human_interventions`, `cost_usd_total` и `cost_usd_per_doc`).

#### 3. Синтаксическая оптимизация *(опционально)* (`ae-optimize-syntactic`)
```bash
ae-optimize-syntactic --dry-run
ae-optimize-syntactic --optimizer distill --run-name "benzimidazole_v2"
ae-optimize-syntactic --optimizer mipro --no-mlflow   # legacy DSPy MIPROv2
```
Артефакты дистилляции сохраняются в `data/processed/<dataset>/syntactic_optimization/distillation/` (`distillation_report.json` с `cost_usd_total`, `distilled_schema.yaml`, `teacher_traces.json`), а готовый агент с `_ae_distillation` записывается в `data/processed/<dataset>/agents/`.

> [!TIP]
> Шаг нужен для адаптации правил и демонстраций под более лёгкого `Student` (`ErrorDrivenDistiller` за 3–5 итераций) или legacy-поиска `MIPROv2`. Чтобы стартовать с инструкции этапа 2, укажите `paths.baseline_prompt_file: "data/interim/<dataset>/semantic_optimization/generated_instruction.txt"` в [`config/core.yaml`](../config/core.yaml). При `ae-extract` система автоматически подхватывает `generated_prompt_file` и совместимый `generated_schema_file` (если совпадает хэш базовой схемы у загружаемого агента).

#### 4. Пакетная экстракция (`ae-extract`)
```bash
ae-extract --agent data/processed/benzimidazole_antibiotics/agents/agent_20261103_201253.json --split test --dry-run
ae-extract --agent data/processed/benzimidazole_antibiotics/agents/agent_20261103_201253.json --split test
```
Итоговые JSON по каждой статье записываются в `data/processed/<dataset>/extracted/{doc_id}.json` (включая метаданные `source_tracking`, без транзиентного `source_evidence` в самих записях), а сводка расходов (`cost_usd_total`, `cost_usd_per_doc`) — в `run_summary.json`.

#### 5. Оценка и слепой Selective HITL арбитраж (`ae-evaluate`)
```bash
# 1) Замороженная оценка + экспорт слепой очереди арбитража (.key.json создаётся рядом):
ae-evaluate --dataset benzimidazole_antibiotics --split test \
  --output-json eval_report.json --export-audit-queue audit_queue.json

# 2) Интерактивный арбитраж или применение готовых вердиктов без перезапуска LLM-судьи:
ae-evaluate --report-json eval_report.json --interactive-audit --export-audit-queue audit_queue.json \
  --output-json eval_report_audited.json
# либо после ручного заполнения queue:
ae-evaluate --report-json eval_report.json --apply-audit-verdicts audit_queue.json \
  --output-json eval_report_audited.json
```

---

## 3. Справочник конфигураций (`config/*.yaml`)

На старте `Settings.load()` автоматически объединяет все YAML из `config/` (кроме `schema.yaml`, который читается отдельно загрузчиком схем). Детальные комментарии по каждому параметру находятся внутри самих файлов:

| Файл | Назначение и ключевые секции |
| :--- | :--- |
| [`config/core.yaml`](../config/core.yaml) | Основные пути (`paths.*` — PDF, GT, `splits.json`, папка ингеста, промпты, агенты, выходы; поддерживают изоляцию через `--dataset` / `--dataset-root`), лимиты дискового и RAM-кэша (`cache`), настройки `circuit_breaker`, а также независимый `semantic_judge` (`provider: "api"`, `google/gemma-4-31b-it`, `enable_cache: false`). |
| [`config/schema.yaml`](../config/schema.yaml) | Описание целевой таблицы: `name`, `visual_domain_profile`, `fields` (тип `str`/`float`/`int`/`bool`/`list`/`dict`/`SubRecord`, описание, `required`, `choices`, диапазоны, `validators`), `compare_fields`, `dedup_key_fields`, `unit_pairs`, `float_tolerance`, доменные `tools`. |
| [`config/baseline_instruction.txt`](../config/baseline_instruction.txt) | Базовая системная инструкция задачи (до оптимизации). |
| [`config/ingestion.yaml`](../config/ingestion.yaml) | Настройки `GeminiParser`: параллелизм (`max_documents`, `max_requests_per_document`), флаги быстрого прохода `execution.*` (`use_inline_pdf`, `merge_t3_t4`, `use_batch_api`, `silent_error_guard`, `adaptive_table_thinking`, `parse_visuals_subdir`), мультипровайдерные стадии (`classify` и `decompose` на `provider: "api"`, `z-ai/glm-5.3-flash`; `render_page_max_size: 768`; `localize` `page_dpi: 150`, `max_output_tokens: 16384`), векторный кроп (`crop`, `padding_ratio: 0.05`), валидация SMILES, OCSR-оракул и **ViCoR** (`molecule.validation`: `validate_rdkit`, `enable_ocsr_oracle`, `max_retries`, `enable_chembl_checks`, `chembl_severity_threshold`, `chembl_exempt_macrocycles`, `chembl_exempt_carbenes`, `visual_roundtrip_mode`, `visual_roundtrip_min_chain_carbons`, `visual_roundtrip_min_heavy_atoms`). |
| [`config/semantic_optimization.yaml`](../config/semantic_optimization.yaml) | Параметры `Anchor + Residual` (`initial_docs`, `step_size`, `f1_threshold`, `min_train_docs: 6`, `strict_f1_threshold: 0.90`, `column_batch_size: 10`, `residual_enabled`, пороги `residual_skip_f1`, `residual_min_col_f1`, `residual_fallback_threshold`, лимиты `residual_max_*`), CPSE (`compile_column_rules_to_schema_descriptions: true`, `max_field_description_chars: 400`), режим HITL (`hitl_mode: "interactive" | "auto"`, `interactive`), `enable_semantic_judge`, защитные параметры (`min_enum_doc_support: 4`, `pareto_regression_threshold: 0.01`, `harmonize_prompt: true`), модель Teacher (OpenRouter без `fp8`-провайдеров в `priority_order`) и опциональная `tier_4a_model`. |
| [`config/syntactic_optimization.yaml`](../config/syntactic_optimization.yaml) | Движок `optimizer: "distill"` (`distill_max_iterations: 4`, `distill_min_improvement: 0.005`, `distill_max_tool_demos: 3`, `distill_max_extraction_demos: 3`, `distill_max_patch_rules: 6`, `distill_cache_teacher_traces: true`), legacy-параметры DSPy MIPROv2 (`num_candidates`, `num_trials`, `max_bootstrapped_demos`, `max_labeled_demos`, `minibatch`, `random_seed`) и модели `llm.student` / `llm.teacher`. |
| [`config/extraction.yaml`](../config/extraction.yaml) | Лимит шагов ReAct (`max_tool_iterations: 20`), `agent_thinking_level: "low"`, опциональные `agent_llm` и `repair_llm`, превентивный пакетный вывод (`structured_output_batch_size: 20`, `max_structured_output_batches: 50`), опциональный режим `manifest_first_batching` (`manifest_batch_size: 20`), Source Tracking (`enable_source_tracking: true`, `source_tracking_policy: "warn"`), CPSE (`include_schema_descriptions: true`), каноническая пост-дедупликация (`enable_record_dedup: true`) и рабочая модель (`enable_sanity_checks: true` задаётся дефолтом Pydantic). |

### Рекомендуемый стек моделей по модулям

Модель настраивается отдельно для каждого модуля (`provider: "gemini"`, `"api"` или `"ollama"`). Проверенный стек `v2`:

| Модуль / стадия | Конфиг | Модель | Ключевые параметры |
| :--- | :--- | :--- | :--- |
| `parse_text`, `localize`, `parse_visuals` | [`ingestion.yaml`](../config/ingestion.yaml) | `gemini-3.8-flash` | `parse_text`/`localize`: `low`; `parse_visuals`: `medium` |
| `classify`, `decompose` | [`ingestion.yaml`](../config/ingestion.yaml) | `z-ai/glm-5.3-flash` | OpenRouter (`provider: "api"`), `classify`: `low`, `decompose`: `medium` |
| `ae-extract` *(опц. `agent_llm`, `repair_llm`)* | [`extraction.yaml`](../config/extraction.yaml) | `gemini-3.8-flash` | `agent_thinking_level: "low"`, `thinking_level: "medium"` |
| `SemanticJudge` *(независимый судья)* | [`core.yaml`](../config/core.yaml) | `google/gemma-4-31b-it` | OpenRouter (`provider: "api"`), `temperature: 0.0`, `enable_cache: false` |
| `ae-optimize-syntactic` (`student`) | [`syntactic_optimization.yaml`](../config/syntactic_optimization.yaml) | `gemini-3.8-flash` | `thinking_level: "medium"` |
| `ae-optimize-semantic`, `teacher` | [`semantic_optimization.yaml`](../config/semantic_optimization.yaml), [`syntactic_optimization.yaml`](../config/syntactic_optimization.yaml) | `qwen/qwen3.5-397b-a17b` | OpenRouter, `reasoning`, `prompt_caching` *(опц. `tier_4a_model` для воркеров)* |

> [!IMPORTANT]
> Не ставьте `thinking_level: "high"` и не используйте модели семейства `Lite` на этапах ингестии, OCSR и экстракции — это снижает точность (см. [методологию](methodology.md#51-критерии-выбора-моделей-teacher-и-student)). Для OpenRouter сохраняйте `require_parameter_support: true`.

> [!NOTE]
> В `v2` из рекомендаций [`EXP-05`](../research/experiments/2026-11-22_exp05_model_routing/report.md) активирована маршрутизация вспомогательных визуальных стадий `classify` и `decompose` на `z-ai/glm-5.3-flash`, а из [`EXP-03`](../research/experiments/2026-11-22_exp03_evaluation_and_validators/report.md) — независимый `semantic_judge: google/gemma-4-31b-it`. Тяжёлые стадии текста, таблиц, графиков, OCSR и базовой экстракции остаются на `gemini-3.8-flash` (при необходимости точечные overrides доступны через `agent_llm`, `repair_llm` и `tier_4a_model`).

---

## 4. Адаптация под новый домен и расширение

Ядро (`ae.core`, `ae.extraction`, `ae.semantic_optimization`) доменно-независимо: адаптация под новую область науки сводится к конфигурации схемы и подключению плагинов без правки графов.

### Новая схема задачи (`config/schema.yaml`)

Задайте `visual_domain_profile` (пресеты `generic`, `organic_molecules`, `coordination_complexes`, `nanomaterials`, `multicomponent` или словарь), поля (`str`, `float`, `int`, `bool`, `list`, `dict`, `SubRecord`, `list[SubRecord]`, `dict[str, SubRecord]`), ограничения значений, `compare_fields`, `dedup_key_fields`, `unit_pairs`, `float_tolerance` и подключаемые `validators`/`tools` (контракт описан в [`src/ae/core/schema/config.py`](../src/ae/core/schema/config.py)):

```yaml
name: catalytic_reactions
visual_domain_profile: coordination_complexes
fields:
  catalyst:
    type: str
    description: "Формула или название катализатора"
    required: true
  yield_percent:
    type: float
    min_value: 0.0
    max_value: 100.0
  smiles:
    type: str
    required: false
    validators:
      - name: smiles
        allow_coordination_complexes: true
        on_error: retry
compare_fields: ["catalyst", "yield_percent", "smiles"]
dedup_key_fields: ["catalyst", "smiles"]
float_tolerance: 0.05
tools:
  - name: assemble_markush_smiles
  - name: resolve_iupac_to_smiles
```

### Декларативные валидаторы полей (`FieldValidatorRegistry`)

Подключаются через `format: "<name>"` или список `validators:` с политиками `on_error: retry | nullify | warn` ([`validators.py`](../src/ae/core/schema/validators.py)):
- **Встроенные правила:** `regex`, `not_regex`, `forbidden_substrings`, `non_empty`, `length`, доменно-независимые количественные валидаторы (`unit`, `numeric_quantity`, `compute` с поддержкой `decimal_separator`, `× 10^n`, `%`, `lgK`, `CFU/mL`), а также лениво загружаемые химические валидаторы `smiles` (включая `allow_coordination_complexes`), `inchi` и `inchikey` (с `same_connectivity` fallback) ([`chemistry.py`](../src/ae/core/schema/domain_validators/chemistry.py)).
- **Свой валидатор и логика сравнения:** реализуйте функцию с возвратом `FieldValidationResult(valid, value, error)`, при желании добавьте `compare_values(val_a, val_b, **params)` для оценки в `RecordMatcher` и зарегистрируйте в `DEFAULT_VALIDATOR_REGISTRY` (или укажите `callable: "pkg.mod:fn"` в YAML).

### Доменные инструменты (`ExtractionToolRegistry`)

Для добавления инструмента агенту (по аналогии с `assemble_markush_smiles` в [`domain_tools/chemistry.py`](../src/ae/core/schema/domain_tools/chemistry.py)) опишите `RegisteredToolProvider` (`name`, `build_tool`, `is_applicable(doc_text)`, `policy_hint`) и зарегистрируйте его в `DEFAULT_TOOL_REGISTRY` ([`tools.py`](../src/ae/core/schema/tools.py)) или через `callable:` в `schema.yaml`.

### Подключение LLM-провайдера и парсера PDF

- **LLM-провайдер:** для DSPy-этапов унаследуйте класс от `BaseHTTPProvider` ([`provider.py`](../src/ae/core/llm/provider.py) — уже включает ретраи, rate limiting и `CircuitBreaker`), переопределите `_prepare_payload` и `_make_request` с записью `self._thread_local.last_usage` и добавьте в `LLM_PROVIDER_REGISTRY`; для LangGraph добавьте ветку в [`create_chat_model`](../src/ae/core/llm/factory.py).
- **Парсер PDF:** унаследуйтесь от `BaseParser` ([`base.py`](../src/ae/ingestion/parsers/base.py)) и зарегистрируйте в `PARSER_REGISTRY` ([`registry.py`](../src/ae/ingestion/parsers/registry.py)).

---

## 5. Логи, MLflow, скрипты и тесты

- **Логи LLM-вызовов:** пишутся в `research/experiments/_runtime/logs/llm/{semantic_optimization,syntactic_optimization,extraction}/` с расходом токенов и стоимостью.
- **Отладочные оверлеи ингестии:** bounding box'ы и сводки сохраняются в `data/interim/<dataset>/ingestion/{doc_id}/debug/`.
- **Дашборд MLflow** (логи `ae-optimize-syntactic` пишутся в `research/experiments/_runtime/mlflow.db`):
  ```bash
  mlflow ui --backend-store-uri sqlite:///research/experiments/_runtime/mlflow.db --port 5000
  ```
- **Полезные скрипты (`scripts/`):**
  - [`ingest.py`](../scripts/ingest.py), [`optimize.py`](../scripts/optimize.py), [`extract.py`](../scripts/extract.py) — тонкие CLI-обёртки;
  - [`fill_predictions.py`](../scripts/fill_predictions.py) — выгрузка сопоставленных предсказаний в CSV через `RecordMatcher`;
  - [`apply_gt_corrections.py`](../scripts/apply_gt_corrections.py) — применение принятых правок к Ground Truth CSV с проверкой RDKit;
  - [`patch_dspy_mipro_zero_bootstrap.py`](../scripts/patch_dspy_mipro_zero_bootstrap.py), [`patch_dspy_none_type.py`](../scripts/patch_dspy_none_type.py) — патчи DSPy;
  - [`slaunch_optimize_pilot.sh`](../scripts/slaunch_optimize_pilot.sh), [`slaunch_optimize_re.sh`](../scripts/slaunch_optimize_re.sh) — шаблоны SLURM-задач (перед использованием адаптируйте кластерные пути).
- **Тесты и статический анализ** (настройки в [`pyproject.toml`](../pyproject.toml)):
  Оффлайн E2E-набор расположен в [`tests/unit/e2e_offline/`](../tests/unit/e2e_offline) (Tiers 1–5: конфигурация/схема/химия, ингестия/экстракция, семантическая оптимизация/оценка, граничные случаи, кросс-фичи, реальные многодокументные сценарии и adversarial-проверки). Архитектура `v2` дополнительно покрыта модульными тестами (`test_pricing.py`, `test_hitl_audit.py`, `test_v2_ocsr_and_routing.py`, `test_v2_source_tracking_and_manifest_batch.py`, `test_v2_cpse_and_auto_hitl.py`, `test_error_driven_distiller.py`), а также регрессионными тестами по итогам аудита (`BUG-001`..`BUG-104`). Для работы `py2opsin` / JRE 21 добавьте `~/.local/bin` в `PATH`; актуальный статус полного offline-набора — `1281 passed` (`1272` unit + `9` integration, `0 failed`):
  ```bash
  PATH="/home/arutamonofu/.local/bin:$PATH" pytest tests/unit -q
  pytest tests/integration -q
  pytest -m "not slow"
  ruff check src tests
  mypy src
  ```
