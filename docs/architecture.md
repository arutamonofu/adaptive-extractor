# Архитектура системы Adaptive Extractor

**Adaptive Extractor** — мультимодальная система извлечения структурированных табличных данных из научных PDF-статей по декларативной YAML-схеме. Документ описывает логику конвейера и устройство подсистем пакета [`src/ae/`](../src/ae).

### Содержание
- [0. Концепция и этапы конвейера](#0-концепция-и-этапы-конвейера)
- [1. Ингестия и визуальный инструмент (`ae.ingestion`)](#1-ингестия-и-визуальный-инструмент-aeingestion)
- [2. Оптимизация: семантический и синтаксический этапы (`ae.semantic_optimization` и `ae.syntactic_optimization`)](#2-оптимизация-семантический-и-синтаксический-этапы-aesemantic_optimization-и-aesyntactic_optimization)
- [3. Граф экстракции (`ae.extraction`)](#3-граф-экстракции-aeextraction)
- [4. Ядро и оценка (`ae.core`)](#4-ядро-и-оценка-aecore)
- [5. Единый глоссарий](#5-единый-глоссарий)

---

## 0. Концепция и этапы конвейера

Научные публикации неоднородны: факты распределены между текстом, многостраничными таблицами, графиками и химическими схемами. Предварительное распознавание всех иллюстраций тратит 80–90% бюджета на нерелевантные блоки (спектры, обзорные рисунки), ручные промпты дороги при переносе на новый домен, а грубый OCR теряет мелкие индексы и радикалы Маркуша.

Чтобы решить эти проблемы, система объединяет отложенное распознавание визуальных блоков и автоматическую двухэтапную адаптацию к задаче:

```mermaid
flowchart LR
    S1["1. Ингестия<br/>ae-ingest<br/>(текст + заглушки)"] --> S2["2. Семантическая оптимизация<br/>ae-optimize-semantic<br/>(правила и схема по GT)"]
    S2 -.-> S4["4. Экстракция<br/>ae-extract<br/>(ReAct + точечный разбор)"]
    S2 --> S3["3. Синтаксический тюнинг (опц.)<br/>ae-optimize-syntactic<br/>(DSPy MIPROv2)"]
    S3 --> S4
    S4 --> S5["5. Оценка качества<br/>ae-evaluate<br/>(Strict + Semantic F1)"]
```

Все стадии пайплайна поддерживают изоляцию по датасетам через `--dataset <name>` или `--dataset-root <dir>` ([`PathsConfig.resolve_dataset`](../src/ae/core/config/paths_settings.py)): входные данные считываются из `data/datasets/<dataset>/`, а промежуточные и итоговые артефакты изолируются в `data/interim/<dataset>/` и `data/processed/<dataset>/` (при отсутствии флагов сохраняется полная обратная совместимость со стандартными путями `config/core.yaml`).

---

## 1. Ингестия и визуальный инструмент (`ae.ingestion`)

Подсистема [`ae.ingestion`](../src/ae/ingestion) разделена на два контура, чтобы не тратить ресурсы VLM заранее:

1. **Первичный проход (`ae-ingest`, оркестратор [`GeminiParser`](../src/ae/ingestion/parsers/gemini/parser.py))** — выполняет лёгкие стадии 01 и 02:
   - по одной странице транскрибирует текст в Markdown и расставляет якоря визуальных блоков (`parse_text`);
   - рендерит компактные превью страниц (длинная сторона до `stages.classify.render_page_max_size`, по умолчанию 768 px, через PyMuPDF; для `Unlabeled*` подгружает соседние `p - 1` и `p + 1`, для `*_dupN` и `*cont*` — `p - 1`), классифицирует иллюстрации (`table`, `chart`, `molecular_structure`, `mixed`), объединяет склеенные продолжения через `merged_from` (с объединением страниц в `v.pages` и чистым удалением тегов продолжений) и сохраняет чистый манифест с аннотациями-заглушками (`manifest_enriched_text.md`).
2. **Ленивая распаковка по запросу (`parse_visuals` → `VisualParsingService`)** — запускается из графа экстракции или при семантической оптимизации только для нужных `visual_id`.

Пример заглушки в рабочем Markdown:

```markdown
<visual id="Table_1" type="table">
Table 1. Antibacterial activity of benzimidazole derivatives 4a-4l
> MIC values (ug/mL) against S. aureus and E. coli for compounds 4a-4l.
</visual>
```

### Артефакты ингестии и кэширование

Класс [`ArtifactManager`](../src/ae/ingestion/parsers/gemini/artifacts.py) сохраняет результаты в `data/interim/ingestion/{doc_id}/` (или `data/interim/<dataset>/ingestion/{doc_id}/` при `--dataset`) по стадиям (`01_parse_text/`, `02_manifest_visuals/`, `03_segment_and_crop_visuals_elements/`, `04_parse_visuals/` или изолированный `execution.parse_visuals_subdir`, а также `debug/`). Для каждой стадии пишется версионированный файл `.stage_meta.json` с отпечатком конфигурации и схемы, который инвалидирует устаревший кэш при смене параметров, сохраняя совместимость со старыми кэшами без метаданных. Повторный запуск поддерживает выборочный сброс через `--from-stage` и обратную совместимость с legacy-каталогом `atoms/`.

### Инструмент `parse_visuals`

Фабрика [`make_visual_parsing_tool`](../src/ae/ingestion/tool.py) создаёт инструмент для ReAct-агента поверх [`VisualParsingService`](../src/ae/ingestion/service.py):
- В рабочем режиме извлечения (`inference`) принимает `visual_ids` и опциональный `target_hint` (например, конкретную панель рисунка); при частичном разборе возвращает оставшиеся нераспакованные подэлементы.
- В режиме `semantic_optimization` параметр `target_hint` скрыт, а подэлементы всегда разворачиваются до корневого рисунка целиком.

```mermaid
flowchart TD
    A["Вызов parse_visuals(visual_ids, target_hint)"] --> B{"Есть кэш в<br/>04_parse_visuals/visuals/{id}.json?"}
    B -- Да --> G["Рендер Markdown из кэша<br/>(0 VLM-токенов)"]
    B -- Нет --> C["Локализация bbox и векторный кроп PyMuPDF<br/>(до 1200 DPI)"]
    C --> D["Декомпозиция составной фигуры<br/>и вырезка подэлементов"]
    D --> E["Модальный VLM-парсинг<br/>(table / chart / molecule)"]
    E --> F{"Химическая структура?"}
    F -- Да --> V["Валидация SMILES в RDKit<br/>+ OCSR-оракул (Formula/HRMS, py2opsin, ChEMBL)<br/>(+ самокоррекция max_retries)"]
    F -- Нет --> H["Сохранение кэша 04_parse_visuals/<br/>и обновление {doc_id}.md"]
    V --> H
    H --> G
```

Ключевые механизмы (настраиваются в [`config/ingestion.yaml`](../config/ingestion.yaml)):
- **Быстрый первичный проход (`execution.*`, EXP-01/ADR-006):** `use_inline_pdf` отправляет одностраничные чанки через `Part.from_bytes` без Files API (−62% HTTP-вызовов), `merge_t3_t4` объединяет декомпозицию и локализацию в один VLM-вызов с fallback, `adaptive_table_thinking` снижает `thinking_level` до `low` для одностраничных таблиц, `use_batch_api` (по умолчанию выключен) переводит `parse_text`/`classify` на Gemini Batch API.
- **Silent-Error Guard ([`silent_error_guard.py`](../src/ae/ingestion/parsers/gemini/stages/silent_error_guard.py)):** детектирует «тихие» пустые/вырожденные ответы (потерянные заглушки, потерю текста вне `<visual>`-блоков и обрезанные таблицы; в Stage 2 триггерит ретрай уже при `unaccounted_count >= 1`) и делает один ретрай при `temperature=0.5`. Простые синтаксические ошибки `<visual>` после неудачного ретрая чинятся детерминированно (`repair_simple_visual_tags()`), а при неисправимых тегах битый результат не кэшируется; библиографические страницы (`<!-- omitted -->`) пропускаются без ретрая только при отсутствии содержательных секций (`Methods`, `Appendix`, `Results` и др.).
- **Адаптивный векторный кроп:** разрешение повышается от 300 до 1200 DPI, пока длинная сторона вырезки не достигнет 2000 px; `crop.padding_ratio = 0.05` предотвращает обрезку подписей.
- **Изоляция домена в ингестии (`visual_domain_profile`, ADR-003):** профиль из `config/schema.yaml` синхронизируется с `IngestionConfig` ([`Settings`](../src/ae/core/config/settings.py), [`profile_utils.py`](../src/ae/ingestion/parsers/gemini/profile_utils.py)). Пресеты (`generic`, `organic_molecules`, `coordination_complexes`, `nanomaterials`, `multicomponent` или кастомный словарь) управляют ленивым включением OCSR, RDKit, Markush и химических подсказок, а для профилей наноматериалов (`keep_microscopy: true`) снимают отбраковку изображений `microscopy` на стадиях манифеста, сегментации и разбора.
- **Валидация RDKit + OCSR-оракул ([`rdkit_validation.py`](../src/ae/ingestion/parsers/gemini/stages/rdkit_validation.py), [`ocsr_oracle.py`](../src/ae/ingestion/parsers/gemini/stages/ocsr_oracle.py)):** помимо синтаксиса и валентности SMILES (с поддержкой `allow_coordination_complexes` и `same_connectivity` fallback для металлокомплексов) детерминированный оракул (`enable_ocsr_oracle`) сверяет структуры кросс-модально — Formula/HRMS из окружающего текста, IUPAC→InChIKey через общий модуль [`opsin_runner.py`](../src/ae/core/schema/domain_tools/opsin_runner.py) (`py2opsin`), настраиваемые проверки ChEMBL (`enable_chembl_checks`, `chembl_severity_threshold`, `chembl_exempt_macrocycles`, `chembl_exempt_carbenes`) и сборки Маркуша; каждая структура получает provenance-статус `verified_exact / unverified_valid / mismatch_flagged` (счётчик сохраняется в `PipelineSummary.mismatch_flagged_smiles`). При ошибке запускается oracle-guided самокоррекция (ADR-010, `max_retries`): в промпт корректора подставляются структурированные ожидания прозы (мотивы заместителей, формула, полный IUPAC-хедер), RDKit-валидные кандидаты проходят детерминированный gate по этим ограничениям и ChEMBL-тяжести. Если VLM явно выставляет `trust_drawing=True` с `prose_conflict_reason`, детерминированный override отключается; в остальных случаях при конфликте связности с разрешённым из прозы IUPAC-хедером применяется детерминированный override (после проверки ChEMBL и `expected_formulas`).
- **Изоляция прогонов и read-only безопасность Stage 04:** перед обработкой документа рабочий `{doc_id}.md` всегда сбрасывается к чистым заглушкам стадии 02, уже распознанные блоки подтягиваются из кэша `parse_visuals_subdir` за 0 VLM-токенов, а кросс-визуальные проверки и `doc_scope` в [`service.py`](../src/ae/ingestion/service.py) работают в режиме read-only без мутации кэшированных артефактов Stage 04. Выходной каталог можно переопределить флагом `ae-ingest --output-dir`.

---

## 2. Оптимизация: семантический и синтаксический этапы (`ae.semantic_optimization` и `ae.syntactic_optimization`)

Оптимизация разделена на два уровня:
1. **Семантическая оптимизация (`ae-optimize-semantic`, основной этап)** — выводит доменные правила («что и по каким критериям извлекать») и уточняет схему по примерам из GT. Даёт главный скачок качества ([см. ADR-002](journal.md#adr-002-семантическая-оптимизация-anchor--residual-с-hitl-как-основной-контур-и-опциональный-dspy-miprov2-2026-11-принято)).
2. **Синтаксическая оптимизация (`ae-optimize-syntactic`, опционально)** — подбирает формулировки инструкции и `few-shot`-примеры с помощью DSPy MIPROv2 под конкретную (например, более лёгкую) Student-модель.

### Семантическая оптимизация (`SemanticOptimizationGraph`)

Граф [`SemanticOptimizationGraph`](../src/ae/semantic_optimization/graph.py) обрабатывает обучающую выборку батчами строго в порядке `splits.json`.

- **Режим Anchor (итерация 1):** полный контрастивный разбор расхождений с эталоном по строкам и колонкам.
- **Инкрементальный режим Residual (итерация ≥ 2):** на новых документах сначала запускается текущий кандидат инструкции. При высоком качестве без расхождений (`F1 ≥ residual_skip_f1`, 0.98) документ пропускается; при критическом провале (ниже 0.35) уходит в полный разбор; в остальных случаях [`residual_analysis.py`](../src/ae/semantic_optimization/steps/residual_analysis.py) анализирует только несовпавшие поля, пропуски и лишние строки, перенося стабильные области правил через carry-forward за 0 вызовов LLM.

```mermaid
flowchart TD
    __start__([START]) --> init_iteration
    init_iteration --> route_init{"Anchor vs Residual"}

    route_init -- "anchor / residual отключён" --> positive_analysis
    route_init -- "residual (iter >= 2)" --> residual_analysis

    residual_analysis --> route_res{"Результат Residual"}
    route_res -- "fallback_positive" --> positive_analysis
    route_res -- "generalization" --> generalization
    route_res -- "zero_delta" --> evaluate_val

    positive_analysis --> negative_analysis
    negative_analysis --> generalization

    generalization --> route_gen{"Проверка HITL"}
    route_gen -- "пересчёт после правки .md / GT" --> positive_analysis
    route_gen -- "пересчёт residual после HITL" --> residual_analysis
    route_gen -- "далее" --> evaluate_val

    evaluate_val --> check{"Критерий остановки"}
    check -- "F1 >= f1_threshold (0.98)<br/>strict_f1 >= strict_f1_threshold (0.90)<br/>train_docs >= min_train_docs (6)" --> finalize
    check -- "Есть ещё батчи train" --> next_iteration
    check -- "Весь train пройден" --> finalize

    next_iteration --> init_iteration
    finalize --> __end__([END])

    classDef nodeClass fill:#f8fafc,stroke:#334155,stroke-width:1px;
    classDef checkClass fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef termClass fill:#e2e8f0,stroke:#0f172a,stroke-width:2px;
    class init_iteration,residual_analysis,positive_analysis,negative_analysis,generalization,evaluate_val,next_iteration,finalize nodeClass;
    class route_init,route_res,route_gen,check checkClass;
    class __start__,__end__ termClass;
```

Основные шаги внутри цикла:
1. **Подготовка визуалов и стратификация строк ([`visual_prep.py`](../src/ae/semantic_optimization/steps/visual_prep.py)):** целиком распаковываются только иллюстрации, связанные с GT и конкурирующими кандидатами (Tier 1); остальные блоки остаются заглушками (Tier 2). Для плотных таблиц выбирается репрезентативное подмножество строк (до `max_rows_per_doc`), а негативный анализ проверяет пропуски по полному документу. Для per-row/per-doc воркеров (включая `visual_prep.py`) может быть задана отдельная лёгкая `tier_4a_model`. Логи пишутся в `research/experiments/_runtime/logs/llm/`.
2. **Генерализация, HITL и гармонизация (64+ колонок, [`generalization.py`](../src/ae/semantic_optimization/steps/generalization.py), [`hitl.py`](../src/ae/semantic_optimization/hitl.py), [`schema_refinement.py`](../src/ae/semantic_optimization/steps/schema_refinement.py)):** синтезируются правила по строкам и колонкам (при широких схемах колонки обрабатываются батчами через `column_batch_size`, по умолчанию `10`), спорные конфликты с дедупликацией тем передаются эксперту в терминал (до 2 раундов HITL с возможностью правки GT или текста). Неизменённые секции предыдущей итерации фиксируются в `locked_sections` **до** аудита противоречий, а финальная гармонизация промпта (`PromptHarmonization`) работает в patch-режиме поверх разблокированных секций (связанные колонки `value`/`units`/`relation` не блокируются при изменении одной из них). После этого выводятся уточнённые ограничения схемы (`generated_schema.yaml`).
3. **Защитные механизмы `SemOpt-Guarded` и гигиена HITL (EXP-04/ADR-009, M3):**
   - **Защита от переобучения:** `KEEP_BASELINE` и `EXPERT RULINGS` очищаются от сырых конкретных литералов и `CASE_PATCH`-инструкций (`only_policy_rules=True`, [`hitl.py`](../src/ae/semantic_optimization/hitl.py)), а `case_patch_audit.json` фиксирует отфильтрованные патчи.
   - **Per-Column Pareto Auto-Rollback:** при падении `semantic` или `strict` F1 любой колонки ниже лучшего значения сверх адаптивного порога `max(pareto_regression_threshold, 1.0 / field_total + 1e-6)` кандидат откатывается (включая `02_consolidation/`, `04_generalization/`, `generated_schema.yaml` и бэкапы `.pre_rollback`) с повторной оценкой; при любом необновлении лучшего кандидата (включая просадку `strict_f1` или ошибку валидации) активные артефакты синхронизируются с `best_iteration` (защита от base drift), а сырые скоры фиксируются в `raw_val_f1_history`.
   - **Управляемая остановка и поддержка enum:** ранняя остановка требует одновременного выполнения `val_f1 >= f1_threshold` (0.98), `strict_f1 >= strict_f1_threshold` (0.90) и `active_train_docs >= min_train_docs` (6). Поле закрывается в enum только при ≥ `min_enum_doc_support` (4) активных train-документах с проверкой подтверждения внутри секции целевого поля.
4. **Валидация и воспроизводимый `--resume`:** прогресс проверяется по `F1` на `val`-сплите. Хэши документов и этапов (`.sha256`, включая полный `doc_input_hash` в `residual_analysis.py` по документу, инструкции, ограничениям схемы и параметрам судьи) строятся по каноническому манифесту стадии 02 (ключ кэша валидации включает `agent_thinking_level`, `structured_output_batch_size` и `thinking_level` судьи), чтобы прерванный запуск восстанавливался без лишних вызовов LLM.

### Опциональный синтаксический тюнинг (DSPy MIPROv2)

Адаптер [`UniversalExtractor`](../src/ae/extraction/agent.py) оборачивает граф LangGraph в `dspy.Module` (с пробросом `config_path`, `dataset_root`, `student_lm` и опционального `semantic_judge`, а также защитой от отката инструкций и состояния агента), позволяя [`CheckpointingMIPROv2`](../src/ae/syntactic_optimization/mipro.py) оптимизировать инструкции и демонстрации через Optuna TPE с логированием в MLflow и поддержкой чекпоинтов при прерывании:

| Режим демонстраций | `max_bootstrapped_demos` | `max_labeled_demos` | Что попадает в промпт |
| :--- | :---: | :---: | :--- |
| Zero-Shot *(чистый тюнинг текста)* | 0 | 0 | Примеров нет; оптимизируется только инструкция |
| Pure Labeled *(по умолчанию)* | 0 | ≥ 1 | Бутстрэппинг отключён; используются только эталонные примеры |
| Pure Bootstrapped | B > 0 | 0 | Только трассы рассуждений, сгенерированные Teacher LLM |
| Hybrid | B > 0 | L > B | До B трасс с рассуждениями + сырые эталоны до L |

Обученный агент сохраняется через [`AgentManager`](../src/ae/extraction/manager.py) в `data/processed/agents/`.

---

## 3. Граф экстракции (`ae.extraction`)

Этап пакетного извлечения (`ae-extract`) работает на конечном автомате LangGraph ([`ExtractionGraph`](../src/ae/extraction/graph.py)):

```mermaid
flowchart TD
    __start__([START]) --> prepare_input
    prepare_input --> prep_check{"Есть нераспакованные визуалы<br/>или активные доменные тулы?"}
    prep_check -- "Да" --> agent_node
    prep_check -- "Нет" --> structured_output_node

    agent_node --> check{"Есть вызовы тулов и<br/>лимит итераций не исчерпан?"}
    check -- "Да" --> tool_node
    check -- "Нет" --> structured_output_node

    tool_node --> loop_check{"Остались доступные визуалы,<br/>невызванные тулы или ошибка?"}
    loop_check -- "Да" --> agent_node
    loop_check -- "Нет" --> structured_output_node

    structured_output_node --> __end__([END])

    classDef nodeClass fill:#f1f5f9,stroke:#475569,stroke-width:1px;
    classDef decision fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef terminal fill:#e2e8f0,stroke:#0f172a,stroke-width:2px;
    class prepare_input,agent_node,tool_node,structured_output_node nodeClass;
    class prep_check,check,loop_check decision;
    class __start__,__end__ terminal;
```

Назначение узлов графа:
1. **`prepare_input`:** сбрасывает рабочий Markdown к чистым заглушкам стадии 02, собирает сводку схемы (без дублирования в системном промпте) и активирует доменные инструменты (`assemble_markush_smiles` для шаблонов Маркуша `[*:1]` и `resolve_iupac_to_smiles` поверх [`opsin_runner.py`](../src/ae/core/schema/domain_tools/opsin_runner.py) с опциональной привязкой `compound_id`, негативным кэшем и таймаутом OPSIN). Если распаковывать нечего и активных тулов нет, граф сразу переходит к структурированному выводу.
2. **`agent_node` и `tool_node`:** узел работает в режиме чистой маршрутизации (EXP-02/ADR-007) — промпт шага явно запрещает текстовые черновики таблиц и прозу (`agent_draft_tokens = 0`), тулы статически привязаны с 1-й итерации, а `domain_reminder` срабатывает однократно без лишнего цикла (`domain_reminder_sent` / `domain_reminder_ever_sent` с бесплатным перехватом на первом триггере). После успешных доменных тулов граф возвращается в `agent_node` (до тех пор, пока агент сам не вызовет терминальный инструмент `finalize_evidence` или не исчерпает бюджет — это позволяет выполнять мульти-серийные Markush-запросы и цепочки тулов; для выходов тулов поддерживается last-write-wins ключ по нормализованному `compound_id`). Бюджет рассуждений на шаге маршрутизации ограничен `agent_thinking_level` (`medium` в [`config/extraction.yaml`](../config/extraction.yaml); опционально переопределяется через `agent_llm`). Повторные вызовы дедуплицируются (до 2 попыток на блок), а когда доступные визуалы и тулы исчерпаны, холостые шаги отсекаются напрямую в финал.
3. **`structured_output_node`:** выравнивает `SystemMessage` для prompt prefix cache (статический префикс с `cache_control` и динамический хвост), при переполнении контекста (`FINISH_REASON_LENGTH`) автоматически переключается из `_run_single` в потоковый пакетный вывод `_extract_records_batched` с курсором и лимитом `max_structured_output_batches` (по умолчанию `50`). Прогоняет проверки адекватности ([`sanity.py`](../src/ae/extraction/sanity.py) — битые символы, чужие алфавиты, повтор строк > 85%, валидаторы полей) и выполняет батчевый ремонт только сбойных полей через `patches`-модель (`repair_llm` или базовая модель при `temperature=0.0`; при базовой `< 0.7` ретрай поднимает до `0.7`). При `enable_record_dedup: true` применяется каноническая пост-дедупликация `_record_dedup_key` (с поддержкой `dedup_key_fields` и `unit_pairs`): SMILES сводятся к InChIKey (RDKit + `chembl_structure_pipeline`), пары `(value, unit)` совместно нормализуются через `pint`, идентификаторные поля защищены от float-искажений (`1e2`, `1.10`). В [`AgentManager`](../src/ae/extraction/manager.py) действует защита от отката инструкций/состояния при загрузке и сохранении агента.

---

## 4. Ядро и оценка (`ae.core`)

Модуль [`ae.core`](../src/ae/core) содержит доменно-независимый фундамент системы.

### Оценка качества (`TaskMetric` и `RecordMatcher`)

[`metrics.py`](../src/ae/core/evaluation/metrics.py) и [`matcher.py`](../src/ae/core/evaluation/matcher.py) сначала оптимально выравнивают предсказанные и эталонные записи Венгерским алгоритмом (`scipy.optimize.linear_sum_assignment` с учётом `float_tolerance` и кратности 10±3/±6/±9), а затем проверяют каждое поле каскадом фильтров:

```mermaid
flowchart TD
    Pair["Сравнение пары полей (Pred vs GT)"] --> Num{"Числовое поле?"}
    Num -- Да --> FloatCheck{"math.isclose(rel_tol=1e-9)?"}
    FloatCheck -- Да --> Match["Совпало (+1)"]
    FloatCheck -- Нет --> Mismatch["Не совпало (0)"]

    Num -- Нет --> Exact{"Равны после чистки пробелов<br/>и унификации тире?"}
    Exact -- Да --> Match
    Exact -- Нет --> ValEq{"Декларативный валидатор<br/>compare_field_values_via_validator"}

    ValEq -- "True (напр. канонич. SMILES)" --> Match
    ValEq -- "False (напр. stereo_diff)" --> Mismatch
    ValEq -- "None (не применимо)" --> Det{"Pure Miss / Pure Addition /<br/>Нарушение field_constraints?"}

    Det -- Да --> Mismatch
    Det -- Нет --> Judge{"Включён enable_semantic_judge?"}
    Judge -- Да --> Batch["Кэш / Батч-судья LLM"]
    Batch -- YES --> Match
    Batch -- NO --> Mismatch
    Judge -- Нет --> Mismatch

    classDef proc fill:#f8fafc,stroke:#334155,stroke-width:1px;
    classDef dec fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    class Pair,Match,Mismatch,Batch proc;
    class Num,FloatCheck,Exact,ValEq,Det,Judge dec;
```

- **Числа и коллекции:** строгая близость (`rel_tol = 1e-9`), порядок-независимое сравнение `list`, `dict` и `SubRecord` (`list[SubRecord]`, `dict[str, SubRecord]`) с учётом `float_tolerance` из схемы.
- **Две метрики за один прогон (EXP-03/ADR-008, M5):** matcher одновременно считает `strict_f1` (точные совпадения и детерминированные валидаторы, без LLM-судьи) и `semantic_f1` (спорные пары разрешает батчевый LLM-судья), а также парное сопоставление `(value, unit)` по `unit_pairs`. Для каждой пары сохраняются `soft_matched_fields`, `judge_reasoning` и телеметрия судьи (`judge_parse_failures`, `thoughts_token_count`), а LRU-кэш вердиктов (`maxsize=10000`) пиннится по `(judge_model_id, schema_constraints_hash, judge_config_signature, context_hash)` с компактным контекстом проекции полей. Пропущенные в ответе судьи ключи не кэшируются как `"NO"` и фиксируются в `judge_parse_failures`.
- **Структурные ошибки:** при венгерском выравнивании применяются нормированные дискриминативные веса колонок (`_compute_discriminative_field_weights`) и порог `min_alignment_score` к `combined_score` (не отрывая пары с константными полями до судьи); после выравнивания стабилизированный POT `sinkhorn_stabilized` + нормализованный `RapidFuzz` размечают пост-хок `duplicate_of_tp` (включая `field_mismatch`), `row_merge` и `row_split`.
- **Детерминированный отсев и плагины:** пустые пропуски, лишние поля при `GT = null` и нарушения ограничений схемы сразу отклоняются; предметную эквивалентность проверяют подключаемые валидаторы (сравнение 2D-графов SMILES с контролем стереохимии, координационных комплексов `allow_coordination_complexes`, `inchi`/`inchikey` с `same_connectivity` fallback в [`chemistry.py`](../src/ae/core/schema/domain_validators/chemistry.py)), а доменно-независимые количества — [`quantity_validators.py`](../src/ae/core/schema/quantity_validators.py): `unit` (`pint`, приставки включая `ppb`, надстрочные индексы, `%`, `lgK` / `logK`, эскалация спорных `C`/`F` и доменных `CFU/mL` / `IU/mL` к судье), `numeric_quantity` (`decimal_separator`, auto-режим `thousands_sep=None`, научная нотация `× 10^n` / `10⁵`, `10±3/±6/±9` и префиксы `>=`/`~`) и `compute` (безопасные выражения `simpleeval` с запретом лексикографических сравнений строк и ограничением степени).
- **Батчевый `SemanticJudge`, guard и `ae-evaluate`:** оценивает только спорные пары с учётом `unit_pairs` (запрет отбрасывания `± SD`/неравенств) и кэширует вердикты. В `LLMConfig` поддержан опциональный слот `semantic_judge` (с fallback на `student`; в EXP-03 валидирован `google/gemma-4-31b-it`, в `config/*.yaml` по умолчанию оставлен `student`). Для безопасной синхронизации разметки реализован [`gt_sync.py`](../src/ae/core/evaluation/gt_sync.py) (обновляет `train`/`val` с проверкой побайтовой инвариантности `test`), а CLI `ae-evaluate` ([`runner.py`](../src/ae/core/evaluation/runner.py)) формирует воспроизводимые dual-reporting отчёты по сплитам, срезам и вариантам GT.

### Схемы, хранилище и LLM-инфраструктура

- **Схемы и плагины ([`ae.core.schema`](../src/ae/core/schema/config.py)):** динамическая сборка Pydantic-моделей из YAML (`str`, `float`, `int`, `bool`, `list`, `dict`, `SubRecord`, `list[SubRecord]`, `dict[str, SubRecord]`), поддержка `visual_domain_profile`, `dedup_key_fields`, `unit_pairs`, а также ленивые реестры валидаторов и доменных инструментов.
- **Хранилище ([`ae.core.storage`](../src/ae/core/storage/__init__.py)):** 5 репозиториев для документов, Ground Truth, упорядоченных сплитов, версионированных агентов и результатов экстракции.
- **Конфиги и LLM ([`ae.core.config`](../src/ae/core/config/loader.py), [`ae.core.llm`](../src/ae/core/llm/provider.py)):** слияние `config/*.yaml` и `.env`, унифицированный учёт `usage` (включая кэшированные и reasoning-токены), автоматическое кэширование префиксов в DSPy, `CircuitBreaker` и запись логов через [`history_logger.py`](../src/ae/core/llm/history_logger.py).

---

## 5. Единый глоссарий

| Термин | Значение в проекте |
| :--- | :--- |
| **Эталонная разметка (Ground Truth, GT)** | CSV-таблица с проверенными ответами эксперта для обучения и оценки. |
| **Сплиты (`train`, `val`, `test`)** | Разделение статей: обучение, контроль прогресса / ранняя остановка и независимый тест. |
| **Отложенное распознавание (Lazy Ingestion)** | Быстрая оцифровка текста PDF с заменой иллюстраций на компактные текстовые заглушки. |
| **Распаковка по запросу (`parse_visuals`)** | Инструмент ReAct-агента для векторной вырезки и разбора нужной фигуры с кэшем в `04_parse_visuals/`. |
| **Семантическая оптимизация (RE)** | Этап `ae-optimize-semantic`: автоматический вывод предметных правил и ограничений схемы из расхождений с GT. |
| **Режим Anchor + Residual** | Гибридная стратегия: полный контрастивный разбор на 1-й итерации и фокус на оставшихся ошибках на следующих. |
| **Участие эксперта (HITL)** | Интерактивное разрешение спорных конфликтов в терминале с сохранением правил и опциональной правкой GT. |
| **Student / Teacher LLM** | Модель-исполнитель извлечения (*Student*) и сильная модель-наставник для анализа правил и промптов (*Teacher*). |
| **UniversalExtractor** | Адаптер между `dspy.Module` (для MIPROv2) и графом LangGraph `ExtractionGraph`. |
| **Sanity Checks и локальный ремонт** | Отлов битых символов, посторонних алфавитов и зацикливаний с точечной перегенерацией только сбойных строк. |
| **TaskMetric и SemanticJudge** | Метрика `F1` поверх Венгерского сопоставления с жёсткими правилами, плагинами и батчевым LLM-судьёй. |
| **Strict / Semantic F1** | Две метрики одного прогона matcher'а: строгая (точные совпадения + детерминированные валидаторы, без судьи) и семантическая (спорные пары разрешает судья). |
| **OCSR-оракул** | Детерминированная кросс-модальная проверка SMILES (Formula/HRMS, `py2opsin`, ChEMBL, Маркуш) со статусами provenance; передаёт циклу самокоррекции структурированные ожидания прозы (ADR-010). |
| **`finalize_evidence`** | Терминальный инструмент ReAct-узла: выход из цикла маршрутизации без текстовых черновиков. |
| **Pareto Auto-Rollback** | Автоматический откат кандидата правил при регрессии F1 любой колонки сверх порога, с контролем восстановления Pareto-фронта. |
