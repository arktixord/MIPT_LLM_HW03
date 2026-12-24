---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen3.5-0.8B
- lora
- function-calling
- tool-calling
- transformers
---

# Qwen3.5-0.8B LoRA adapter for JSON tool calling (HW3)

- **Автор:** `Кобук Михаил Геннадьевич`, **группа:** `М05-604г`
- **Базовая модель:** `Qwen/Qwen3.5-0.8B` (веса базы не изменялись)
- **Тип адаптера:** PEFT LoRA, `r=16`, `alpha=32`, `dropout=0.05`, `bias="none"`,
  `task_type="CAUSAL_LM"`, target modules — все 10 линейных проекций:
  `q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj`
  (10 223 616 обучаемых параметров).

## Обучение

- Данные: `data/train.jsonl` (5000 строк) + 1250 (20% итоговой выборки) синтетических
  no-tool примеров, детерминированно построенных из `train.jsonl` (seed 1042):
  удаляются инструменты из эталонных вызовов, сохраняются дистракторы, `answers=[]`.
  Итого 6250 примеров, 1 эпоха, 391 оптимизационный шаг.
- Гиперпараметры: `batch_size=4`, `grad_accum=4` (эффективный батч 16), `lr=2e-4`,
  cosine-расписание, 12 шагов warmup, `max_length=1536`, сортировка батчей по длине
  (`group_by_length`), gradient checkpointing, база загружена в `float16` без AMP
  (стабильные градиенты, без `grad_norm=nan`).
- Железо: Tesla T4 16 ГБ; обучение 39.6 мин, пиковая память 13.80 ГБ. На первом шаге
  аллокатор выдал предупреждение OOM (запрос 4.33 ГБ при 3.40 ГБ свободных), но
  выделение было повторено и обучение прошло все 391 шаг без аварии (выдержка лога —
  `results/logs/train_final_excerpt.log`).
- Формат промпта (одинаков для обучения и инференса): системная инструкция требует
  только JSON-список вызовов `[{"name": ..., "arguments": {...}}]` или `[]`, если
  подходящего инструмента нет; пользовательское сообщение —
  `Tools:\n<JSON-список инструментов>\n\nQuery: <запрос>`. Генерация жадная,
  `max_new_tokens=512`. Парсер принимает только корректный топ-уровневый JSON.

## Метрики (dev, 300 примеров, официальный `score.py`)

| Метрика | Значение |
| --- | ---: |
| accuracy (точное совпадение вызовов) | 0.8100 |
| name_accuracy | 0.9500 |
| valid_share | 0.9900 |
| с инструментом (240) | 0.7792 |
| без инструмента (60) | 0.9333 |

На тесте (`data/test_inputs.jsonl`, 500 строк) доля разобранных ответов — 0.996.

## Использование

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype="float16")
model = PeftModel.from_pretrained(base, "<path-or-hf-id-adaptor>").to("cuda").eval()
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
```

Или из репозитория: `python predict.py --adapter <path-or-hf-id-adaptor>
--input data/test_inputs.jsonl --output test_answers.jsonl`.
Промпт должен совпадать с `common.py` (`common.SYSTEM_PROMPT` и `build_user_content`).

## Ограничения

Модель 0.8B; основная часть ошибок dev — расхождения аргументов с эталоном (42 из 57:
метрика требует точного совпадения, включая пустые `{}`), 7 — не та функция/число
вызовов, 4 — лишний вызов, 3 — неразбираемый JSON, 1 — пропущенный вызов. Возможны
ошибки на длинных схемах инструментов. На T4 пик 13.8 ГБ из 16 ГБ — запас ~2 ГБ;
при увеличении батча/длины контекста возможен OOM. Код и карточка подготовлены с
использованием помощи LLM (разрешено условиями задания).
