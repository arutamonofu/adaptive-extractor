# План живого эксперимента: `freeze-product-v1` (2026-12-06)

- **Статус:** Ожидает подтверждения пользователя (Фазы 1–2 завершены оффлайн, платные вызовы не выполнялись)
- **Базовый отчёт:** [`2026-11-21_benzimidazole_post_audit_eval`](../2026-11-21_benzimidazole_post_audit_eval/report.md)
- **Состояние Git:** ветка `main`, `HEAD = 7ed2791` (1 коммит документации поверх тэга `freeze-product-v1` / `28c4c5a`), рабочее дерево чистое (новые файлы только в папке эксперимента).

---

## 1. Контроль неизменности и Pre-Flight

### Зафиксированные SHA256 неприкосновенных артефактов
- `data/processed/agents/agent_20261126_155927.json`:
  `8739996a80c9a24d77070cd5b2a46efeadc30c624f331d5bd532f6e749716d3b`
- `data/interim/semantic_optimization/generated_instruction.txt`:
  `7321970a8ba7106d9610503a3fda41aa86b7ed31d3e9d4b7475f97e8f77ff661`

### Изоляция артефактов
- Используется изолированный профиль конфигурации [`config_snapshot/`](config_snapshot/), где в [`config_snapshot/core.yaml`](config_snapshot/core.yaml) поле `paths.extracted_dir` перенаправлено в `research/experiments/2026-12-06_freeze_product_v1_live_eval/raw/extracted`.
- `paths.ingestion_dir` (`data/interim/ingestion`), `paths.agents_dir` (`data/processed/agents`) и `paths.generated_prompt_file` (`data/interim/semantic_optimization/generated_instruction.txt`) оставлены только для чтения — этап ингестии (VLM) и `semantic_optimization` не перезапускаются, кэши и замороженный агент не перезаписываются.

### Проверка среды (Pre-Flight)
- **Python / `.venv`:** OK, `pytest tests/unit -q` -> **1039 passed, 1 warning** (53.74s).
- **API-ключи в `.env`:** `GEMINI_API_KEY=True`, `OPENROUTER_API_KEY=True`.
- **JRE 21 (`py2opsin`):** симлинк `/home/arutamonofu/.local/bin/java -> /home/arutamonofu/.local/opt/temurin-jre/bin/java` присутствует (для живых прогонов вне песочницы требуется `PATH="/home/arutamonofu/.local/bin:$PATH"`).
- **Входные артефакты ингестии:** все 4 целевых документа (`acsomega.2c06142`, `j.bmcl.2018.03.046`, `j.bioorg.2019.103252`, `cjoc.202200326`) уже присутствуют в `data/interim/ingestion/`.

---

## 2. Гипотезы (проверка доработок M1–M6 на живых документах)

1. **Prefix Cache & Token Efficiency (M4):** выравнивание префикса системного промпта и кэширования снижает долю некэшированных входных токенов при повторных вызовах `agent_node` и `structured_output_node` (`enable_cache: false` для response-кэша в `extraction.yaml`, работает провайдерский prefix cache).
2. **Auto-Batching & Field Repair на плотных документах (M4):** на плотной статье (`j.bmcl.2018.03.046`, 144 строки GT) при риске усечения `max_output_tokens=65536` либо срабатывает штатное продолжение батчами (`max_structured_output_batches: 50`), либо извлечение завершается с 100% полнотой без потери хвоста записей и с минимальным числом `field_repair` / ошибок валидации.
3. **Dual-Reporting Evaluation (M5):** `ae.core.evaluation.runner` корректно строит strict и semantic (`SemanticJudge`) отчёты по заданным срезам без ручной постобработки, а также диагностику качества и телеметрию судьи.
4. **Переносимость на unseen `test` (опционально, расширенный вариант):** на отложенных статьях (`j.bioorg.2019.103252`, `cjoc.202200326`) замороженный агент сохраняет высокое качество извлечения без деградации на новых таблицах и структурах.

---

## 3. План прогонов и оценка бюджета

| Шаг / Вариант | Документ(ы) | Сплит | GT строк | Что запускается | Что переиспользуется оффлайн | Оценка стоимости / Верхний лимит |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Run 0 (Smoke)** | `acsomega.2c06142` | `val` | 16 | `scripts/extract.py` (`n=1`, `gemini-3.8-flash`) + strict eval | `data/interim/ingestion`, `agent_20261126_155927.json`, `generated_instruction.txt` | ~$0.02–$0.04 (cap $0.08) |
| **Минимальный (Run 0 + Run 1)** | + `j.bmcl.2018.03.046` | `val` | 16 + 144 = 160 | `scripts/extract.py` + `ae.core.evaluation.runner` (strict + SemanticJudge) | То же + сравнение с baseline `2026-11-21` | **~$0.08–$0.20 (cap $0.35)**; strict eval $0, judge ~$0.01–$0.02 |
| **Расширенный (+ Run 2)** | + `j.bioorg.2019.103252`, `cjoc.202200326` | `test` | 160 + 8 + 114 = 282 | То же для `n=4` (`val` 2 + `test` 2) + dual-reporting | То же (ингестия всех 4 статей уже готова) | **~$0.20–$0.45 (cap $0.80)**; strict eval $0, judge ~$0.01–$0.02 |

---

## 4. Точные CLI-команды для Фазы 3 (после подтверждения)

### Шаг 1. Smoke-прогон (`n=1`, `acsomega.2c06142`)
```bash
PATH="/home/arutamonofu/.local/bin:$PATH" .venv/bin/python scripts/extract.py \
  --config research/experiments/2026-12-06_freeze_product_v1_live_eval/config_snapshot \
  --agent data/processed/agents/agent_20261126_155927.json \
  --document-ids acsomega.2c06142
```

### Шаг 2 (Минимальный вариант). Плотный `val`-документ (`j.bmcl.2018.03.046`)
```bash
PATH="/home/arutamonofu/.local/bin:$PATH" .venv/bin/python scripts/extract.py \
  --config research/experiments/2026-12-06_freeze_product_v1_live_eval/config_snapshot \
  --agent data/processed/agents/agent_20261126_155927.json \
  --document-ids j.bmcl.2018.03.046
```

### Шаг 3 (Только для Расширенного варианта). Unseen `test` (`j.bioorg.2019.103252`, `cjoc.202200326`)
```bash
PATH="/home/arutamonofu/.local/bin:$PATH" .venv/bin/python scripts/extract.py \
  --config research/experiments/2026-12-06_freeze_product_v1_live_eval/config_snapshot \
  --agent data/processed/agents/agent_20261126_155927.json \
  --document-ids j.bioorg.2019.103252,cjoc.202200326
```

### Шаг 4. Оценка (`ae.core.evaluation.runner`, strict + SemanticJudge)
Для `val`-среза (Минимальный вариант):
```bash
PATH="/home/arutamonofu/.local/bin:$PATH" .venv/bin/python -m ae.core.evaluation.runner \
  --config research/experiments/2026-12-06_freeze_product_v1_live_eval/config_snapshot \
  --extracted-dir research/experiments/2026-12-06_freeze_product_v1_live_eval/raw/extracted \
  --split val \
  --slice smoke_val=acsomega.2c06142,j.bmcl.2018.03.046 \
  --agent data/processed/agents/agent_20261126_155927.json \
  --instruction data/interim/semantic_optimization/generated_instruction.txt \
  --output-json research/experiments/2026-12-06_freeze_product_v1_live_eval/eval_val.json \
  --output-markdown research/experiments/2026-12-06_freeze_product_v1_live_eval/eval_val.md
```
Для `test`-среза (при выборе Расширенного варианта):
```bash
PATH="/home/arutamonofu/.local/bin:$PATH" .venv/bin/python -m ae.core.evaluation.runner \
  --config research/experiments/2026-12-06_freeze_product_v1_live_eval/config_snapshot \
  --extracted-dir research/experiments/2026-12-06_freeze_product_v1_live_eval/raw/extracted \
  --split test \
  --slice unseen_test=j.bioorg.2019.103252,cjoc.202200326 \
  --agent data/processed/agents/agent_20261126_155927.json \
  --instruction data/interim/semantic_optimization/generated_instruction.txt \
  --output-json research/experiments/2026-12-06_freeze_product_v1_live_eval/eval_test.json \
  --output-markdown research/experiments/2026-12-06_freeze_product_v1_live_eval/eval_test.md
```
