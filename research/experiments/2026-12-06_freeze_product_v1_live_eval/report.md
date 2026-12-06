# Эксперимент: живая валидация `freeze-product-v1` на `val` и unseen `test` (2026-12-06)

- **Статус:** Завершён
- **Базовый прогон:** [`2026-11-21_benzimidazole_post_audit_eval`](../2026-11-21_benzimidazole_post_audit_eval/report.md)
- **Состояние кода:** ветка `main`, `HEAD = 7ed2791` (тэг `freeze-product-v1` / `28c4c5a`), модель `gemini-3.8-flash`
- **Выборка (`n=4`):**
  - `smoke_val` (`val`, 2 документа, 160 строк GT): `acsomega.2c06142` (16), `j.bmcl.2018.03.046` (144)
  - `unseen_test` (`test`, 2 документа, 122 строки `post_audit` GT): `cjoc.202200326` (114), `j.bioorg.2019.103252` (8)
- **Файлы:** [`plan.md`](plan.md), [`report.md`](report.md), [`metrics.json`](metrics.json), [`eval_val.json`](eval_val.json), [`eval_val.md`](eval_val.md), [`eval_test.json`](eval_test.json), [`eval_test.md`](eval_test.md), [`config_snapshot/`](config_snapshot/)

---

## 1. Контроль неизменности и изоляция

SHA256 неприкосновенных файлов до и после эксперимента идентичны:
- `data/processed/agents/agent_20261126_155927.json`: `8739996a80c9a24d77070cd5b2a46efeadc30c624f331d5bd532f6e749716d3b`
- `data/interim/semantic_optimization/generated_instruction.txt`: `7321970a8ba7106d9610503a3fda41aa86b7ed31d3e9d4b7475f97e8f77ff661`

Ингестия и `semantic_optimization` не перезапускались (`$0`); результаты сохранены в изолированный каталог `raw/extracted/`. В [`config_snapshot/extraction.yaml`](config_snapshot/extraction.yaml) для прогонов 1–2 выставлено `temperature: 1.0` (LangChain для `gemini-3.8-flash` принудительно использует дефолты модели).

---

## 2. Сводная таблица качества: Baseline (`2026-11-21`) vs `freeze-product-v1`

| Срез / Документ | Сплит | GT (`post_audit`) | Pred | Baseline (`2026-11-21`) Sem F1 | **`freeze-product-v1` Sem F1** | **`freeze-product-v1` Strict F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `acsomega.2c06142` | `val` | 16 | 16 | 1.0000 | **1.0000** | **1.0000** |
| `j.bmcl.2018.03.046` | `val` | 144 | 144 | **1.0000** | 0.9742 | 0.8571 |
| **Срез `smoke_val` (Micro / Macro)** | `val` | **160** | **160** | — | **0.9768 / 0.9871** | **0.8714 / 0.9286** |
| `cjoc.202200326` | `test` | 114 | 114 | *(unseen)* | **1.0000** | **1.0000** |
| `j.bioorg.2019.103252` | `test` | 8 | 7 | *(unseen)* | **0.9333** | **0.9333** |
| **Срез `unseen_test` (Micro / Macro)** | `test` | **122** | **121** | *(unseen)* | **0.9956 / 0.9667** | **0.9956 / 0.9667** |

### По полям (срезы `smoke_val` / `unseen_test`, `post_audit`)
- `smoke_val`: `target_type`, `target_relation`, `target_value`, `target_units` = **1.0000** (Strict и Semantic); `bacteria` = **0.9875** Semantic (`0.2500` Strict); `compound_id` = **0.9500**; `smiles` = **0.9000**.
- `unseen_test`: все 7 полей (`compound_id`, `smiles`, `target_type`, `target_relation`, `target_value`, `target_units`, `bacteria`) = **0.9918** (Strict и Semantic).

---

## 3. Эффективность, Prefix Cache и механизмы M1–M6

| Прогон | Документы | Вызовов LLM (`extract`) | Input токены | Cached (hit rate) | Output токены (reasoning) | `auto-batching` / `field_repair` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Smoke (`21:18:43`) | `acsomega.2c06142` | 5 | 111,851 | 63,834 (**57.1%**) | 7,922 (5,656) | 0 / 0 |
| Dense val (`21:21:53`) | `j.bmcl.2018.03.046` | 5 | 92,167 | 47,046 (**51.0%**) | 55,495 (39,247) | 0 / 0 |
| Unseen test (`21:33:29`) | `cjoc.202200326`, `j.bioorg.2019.103252` | 8 | 219,108 | 77,050 (**35.2%**) | 42,590 (28,522) | 0 / 0 |
| **Итого (`n=4`)** | **4 документа** | **18** | **423,126** | **187,930 (44.4%)** | **106,007 (73,425)** | **0 / 0** |

- **Prefix cache (M4):** на повторных вызовах `agent_node` внутри одного документа hit rate достигает **71–91%** (суммарно 44.4% по всем вызовам с учётом `structured_output_node` и первых шагов).
- **Auto-batching и Field Repair (M4):** на всех 4 статьях не сработали (`0`), так как даже плотные документы (`j.bmcl.2018.03.046` — 144 записи, `31,364` output-токенов; `cjoc.202200326` — 114 записей, `17,944` output-токенов) уверенно уложились в лимит `max_output_tokens = 65536` без усечения и ошибок валидации.
- **Dual-Reporting Evaluation (M5):** `ae.core.evaluation.runner` отработал штатно по `pre_audit` и `post_audit` с `0` `judge_parse_failures` и `0` `judge_api_errors`.
- **OCSR & `py2opsin` (M2):** с `PATH="/home/arutamonofu/.local/bin:$PATH"` `py2opsin` IUPAC oracle (JRE 21) был активен и валидировал структуры через RDKit без сбоев.

---

## 4. Разбор ошибок (Error Analysis)

1. **`j.bioorg.2019.103252` (`test`, 7/8 записей, 1 FN):**
   - Пропущена 1 запись: `compound_id='25'`, `bacteria='S. aureus'`, `target_value='3.12'` (при этом `('25', 'MRSA', '6.25')` извлечена корректно). Все остальные 7 записей совпали строго по всем 7 полям.
2. **`j.bmcl.2018.03.046` (`val`, 144/144 записей, Strict F1 = `0.8571`, Semantic F1 = `0.9742`):**
   - **Формат `bacteria` (`strict = 0.25`, `semantic = 0.9875`):** все 24 записи `Methicillin-Resistant Staphylococcus aureus N315` извлечены точно (сноска таблицы раскрыта), но для `S. aureus` / `E. coli` модель сохранила сокращённую форму из заголовков таблиц, тогда как GT хранит полные названия (`Staphylococcus aureus`, `Escherichia coli`). `SemanticJudge` корректно засчитывает эту эквивалентность.
   - **Небольшая просадка `compound_id` (`0.95`) / `smiles` (`0.90`):** при `144/144` записях возникло несколько локальных расхождений в `smiles`/`compound_id` (вероятно, из-за стохастичности `parse_visuals` при `temperature=1.0`).
3. **`cjoc.202200326` (`test`, 114/114) и `acsomega.2c06142` (`val`, 16/16):** **1.0000** по Strict и Semantic F1 без единой ошибки.

---

## 5. Выводы и рекомендации

1. **Переносимость подтверждена:** на unseen `test` (`cjoc.202200326` + `j.bioorg.2019.103252`) достигнуто **Micro-F1 = 0.9956** (Strict и Semantic совпадают), в том числе **1.0000** на плотной статье из 114 записей.
2. **Prefix cache работает стабильно:** 44.4% всех входных токенов обслужены из кэша (до 91% на шагах `agent_node`).
3. **Что делать дальше:**
   - **Масштабирование на весь `test` (6 документов, 285 строк `post_audit`):** целесообразно — 2 из 6 статей уже пройдены с Micro-F1 = 0.9956; оставшиеся 4 статьи (`j.bmc.2014.09.008`, `j.ejmech.2014.06.004`, `0929867329666220407094430`, `s13065-018-0479-1`) дадут полную финальную оценку продукта.
   - **Точечно проверить `j.bioorg.2019.103252` (`cid=25`, `S. aureus`):** убедиться, почему в `parse_visuals`/тексте потерялась 1 строка с `3.12`.
   - **Для strict-метрики на `bacteria`:** при желании выровнять strict-оценку без судьи стоит использовать канонизацию `S. aureus` ↔ `Staphylococcus aureus` в нормализаторе матчера, не меняя промпт.
