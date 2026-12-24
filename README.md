# ДЗ 3. LoRA: учим маленькую модель вызывать инструменты

- **ФИО:** `Кобук Михаил Геннадьевич`
- **Группа:** `М05-604г`
- **Адаптер:** `https://huggingface.co/arktixord/qwen3.5-0.8b-tool-lora`

Модель: `Qwen/Qwen3.5-0.8B` (обучаются только LoRA/QLoRA-адаптеры, веса базы не меняются).
Данные: `data/train.jsonl`, `data/dev.jsonl`, `data/test_inputs.jsonl` из материалов курса
(в репозиторий не коммитятся, см. раздел «Данные»).

## Данные

Скопировать папку `homeworks/hw03_lora_tools/data` из ветки `mipt_26f`
репозитория курса в `./data`:

```bash
git clone --depth 1 --branch mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git /tmp/LLM_MIPT
cp -r /tmp/LLM_MIPT/homeworks/hw03_lora_tools/data ./data
```

## Окружение

В Colab с T4 (torch 2.14.1 уже установлен; не переустанавливаем его из requirements).
Для локальной установки сначала поставиь torch отдельно (`pip install torch==2.14.1`),
затем остальные закреплённые версии:

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --name final --max-train-samples 5000 --no-tool-frac 0.2 \
  --rank 16 --alpha 32 --target-modules all --epochs 1 \
  --batch-size 4 --grad-accum 4 --lr 2e-4 --dtype float16 \
  --output-dir outputs/final_adapter \
  --metrics-out outputs/metrics_final.json \
  --dev-output outputs/dev_answers_final.jsonl \
  --raw-output outputs/raw_dev_answers_final.jsonl \
  --errors-output outputs/errors_final.jsonl
```

`train.py` также используется для вариантов эксперимента (LoRA/QLoRA/DoRA,
`--rank`, `--alpha`, `--target-modules attention|all`, `--quant 4bit`, `--use-dora`,
`--epochs`). По умолчанию включены gradient checkpointing, сортировка батчей по длине
(`train_sampling_strategy=group_by_length`) и синтетические no-tool примеры:
20% обучающей выборки строятся детерминированно из `data/train.jsonl` (seed `seed+1000`):
из списка `tools` удаляются инструменты, вызываемые в эталоне, а `answers` становится `[]`;
остальные инструменты-дистракторы сохраняются.

Весь цикл экспериментов и замеров запускается одной командой на двух GPU
(по умолчанию `--final-samples 5000 --variant-samples 400 --variant-dev-limit 0
--no-tool-frac 0.2`, где 0 означает полный dev):

```bash
python pipeline.py --gpus 0,1
```

## Predict

```bash
python predict.py --adapter outputs/final_adapter \
  --input data/test_inputs.jsonl --output test_answers.jsonl \
  --raw-output outputs/raw_test_answers.jsonl

python predict.py --adapter none \
  --input data/test_inputs.jsonl --output test_answers_base.jsonl \
  --raw-output outputs/raw_test_answers_base.jsonl
```

Метрика на dev:

```bash
python score.py --pred outputs/dev_answers_final.jsonl --ref data/dev.jsonl \
  --errors outputs/errors_final.jsonl
```

## Файлы

- `train.py` — обучение адаптера (LoRA/QLoRA/DoRA), оценка на dev, синтетические no-tool примеры.
- `predict.py` — генерация ответов базой или адаптером (с сохранением сырых ответов).
- `common.py` — промпт, строгий парсер/стоп-критерий JSON, генерация, загрузка модели.
- `pipeline.py` — параллельный запуск всех экспериментов и замеров.
- `build_experiments.py`, `analyze_errors.py`, `evaluate_predictions.py`, `collect_results.py` — агрегация метрик и сборка `results/`.
- `test_answers_base.jsonl`, `test_answers.jsonl` — ответы на `test_inputs.jsonl`.
- `experiments.csv` — сравнение вариантов адаптера и эпох.
- `results/` — компактные артефакты проверки (метрики, CSV, разбор ошибок, статистика теста, summary).
- `model_card.md` — карточка итогового адаптера (копируется в `outputs/final_adapter/README.md`).
- `report.md` — отчёт до 1500 слов.
