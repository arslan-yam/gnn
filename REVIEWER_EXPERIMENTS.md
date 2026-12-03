# Эксперименты A–C для рецензентов: инструкция по запуску

Три проверки закрывают самые вероятные вопросы рецензентов к статье (`paper/main.pdf`):

| Id | Вопрос | Драйвер | Железо |
|---|---|---|---|
| A | Error bars для Peptides-func (сейчас один сид, appendix Table 9) | `experiments.exp_real peptides` с `E8_PEP_SEEDS=1,2` | GPU (CUDA или MPS), можно CPU |
| B | Работает ли правило, если у каждого слоя свои `W_Q`, `W_K` (Sec. 10, Model scope) | `experiments.exp_layerwise` | CPU |
| C | Работает ли правило с value-матрицей и residual | `experiments.exp_value` | CPU |

Короткая шпаргалка команд — `RUN_COMMANDS.md`. Всё запускается через `scripts/run_reviewer.sh` из корня репозитория. Каждый шаг можно прервать и перезапустить: готовые задачи пропускаются.

## Подготовка

```bash
git clone https://github.com/arslan-yam/gnn.git && cd gnn
python3 -m pip install -r requirements.txt   # Python 3.12+; любая свежая torch подходит
pip freeze > env.txt                          # приложить к результатам
```

- Для B и C данные не нужны: графы синтетические и генерируются в коде. Сохранённые сети тоже не нужны — базовая линия (обычная `qk_cool`) уже посчитана в `results/learned_trained.json`.
- Для A нужен Peptides-func в `data/raw/peptides_func/peptidesfunc/{train,val,test}.pt`. Скачать zip по ссылке из `data/README.md`, распаковать, сверить SHA-256 там же.

Проверка, что всё ставится и работает (около минуты, пишет только `*_smoke*`-файлы, они в `.gitignore`):

```bash
RV_SMOKE=1 WORKERS=2 python3 -m experiments.exp_layerwise synthetic train analyze summary
RV_SMOKE=1 WORKERS=2 python3 -m experiments.exp_value synthetic train analyze summary
```

## A: сиды Peptides-func

```bash
./scripts/run_reviewer.sh peptides            # сиды 1 и 2, устройство: cuda, иначе mps, иначе cpu
```

- Протокол тот же, что у сида 0 (`exp_real.py`: 6 моделей × K ∈ {2, 8, 32} + MLP, 30 эпох, Adam 1e-3, cosine). Строки дописываются в `results/real_E8_peptides.jsonl` с полем `seed`; старый сид не трогается.
- На M1 один сид шёл около 5,5 ч (GPU и CPU параллельно). Чтобы так же загрузить и CPU, во втором терминале после старта первого запустить `E8_DEVICE=cpu E8_THREADS=6 E8_PEP_SEEDS=1,2 python3 -m experiments.exp_real peptides`. Задачи делятся через `results/real_E8_claims`. Скрипт очищает эту папку при старте, поэтому второй процесс запускать вручную, а не вторым вызовом скрипта.
- Скрипт в конце пересобирает таблицы (`paper/make_tables.py`); Table 9 получает ± по сидам автоматически.
- Если хватает времени, можно пересчитать и сид 0 на том же железе (`E8_PEP_SEEDS=0`). Но строки с сидом 0 уже есть в файле: перед этим перенести старые строки в отдельный файл и написать об этом в отчёте.

## B: послойные W_Q, W_K

Модель `qk_untied` (`gnnlimit/models.py`) — та же `qk_cool`, но у каждого слоя свои `W_Q^(l)`, `W_K^(l)`. Все они в начале равны I, и к лоссу добавлен штраф за дрейф `lam · Σ_l (‖W_Q^(l+1) − W_Q^(l)‖² + ‖W_K^(l+1) − W_K^(l)‖²)`.

- **B0 (synthetic, без обучения).** Контекстный SBM из E9 (4 × 150 вершин, σ = 0.3, сдвиг ν ∈ {0, 1.5}), скоры `J_t = J + 2η (t+1)^(−p) H_t` со свежей случайной `H_t` в каждом слое, η ∈ {0.1, 0.3, 1}, p ∈ {0, 0.5, 1, 2}, 5 сидов, 4000 слоёв. Правило на слое t1 ∈ {0, 5, 20} со скором этого слоя (`own`) и со средним `J` (`mean`).
- **B1 (train).** Протокол `exp_train_qk.py`: 3 режима CSBM + 2 варианта колец, K ∈ {8, 16, 32, 64}, сиды 0–4, обе сетки (base и cold start 1/30) по 4 конфигурации, lam ∈ {0, 1e-3, 1e-2, 1e-1}. Состояния — в `results/layerwise_states/`.
- **B1 (analyze).** Для каждой выбранной сети (лучшая по val из двух сеток) динамика прогоняется до 4000 слоёв её же послойными скорами, после K повторяется последний слой. Правило применяется на t1 ∈ {0, 5, 20, K} со скором слоя t1 (`own`) и со скором последнего слоя (`last`). Дополнительно считаются профиль дрейфа `δ_l = ‖J^(l+1) − J^(l)‖_F / ‖J^(l)‖_F`, accuracy на K и на 4000, доля неразрешённых рёбер.
- **Целевой результат:** ARI предсказания против дрейфа скора (`drift_max`, `dist_to_last`) и сравнение с tied-сетями из `learned_trained.json` (они уже в сводной таблице).

**Cut-balance (B0, C0, B1, C).** Для каждой динамики считается `K_t = max |log α_ij − log α_ji|` по рёбрам на слоях t = 1, 2, 4, …, 4096: отдельно по всем рёбрам и только внутри итоговых кластеров (`cut_balance` в JSON; в сводках `cut_balance_max`, `cut_balance_in_max` — максимум по t ≥ 16, и наклоны по log t). Это проверка условия cut-balance (Hendrickx–Tsitsiklis) для подхода к сходимости при `J_s ≻ 0`.

## C: value-матрица и residual

Модель `qk_val`; `W_V` общая для всех слоёв, скоры как у `qk_cool`.

| Вариант | Слой | Инициализация |
|---|---|---|
| `orth` | `z ← Att(z) z W_Vᵀ`, `W_V` ортогональная | I |
| `free` | `z ← Att(z) z W_Vᵀ` | I |
| `lazy0.25`, `lazy0.5` | `z ← (1 − α) z + α Att(z) z` | — |
| `lazy_free0.5` | `z ← (1 − α) z + α Att(z) z W_Vᵀ` | I |
| `res` | `z ← z + Att(z) z W_Vᵀ` | 0 |

- **C0 (synthetic).** Тот же SBM, что в B0, с фиксированными случайными `W_V`: ортогональная; `I + ηG` как есть и нормированная на спектральную норму, η ∈ {0.03, 0.1, 0.3}; lazy с α ∈ {0.25, 0.5}; residual с `W_V = wI`, w ∈ {0.05, 0.2}; скалярная `W_V = wI`, w ∈ {0.98, 0.995, 1, 1.005, 1.02} — проверка следствия «value-матрица сохраняет порог ⇔ сохраняет нормы» (разбиение считается по `Z_t / w^t`).
- **C (train / analyze).** Та же сетка задач, что в B1, по всем 6 вариантам. Динамика до 4000 слоёв со своим правилом обновления. Предельное разбиение: рёбра короче 1e-6 × (RMS-разброс финальных признаков) сливаются — масштаб берётся от финальных признаков, потому что с `W_V` масштаб меняется с глубиной. Если признаки разбегаются (> 1e150), прогон останавливается и помечается `diverged`.
- Accuracy на 4000 слоях для `orth` и `free` мало что значит: признаки продолжают поворачиваться после K, а readout обучен на глубине K. Смотреть в первую очередь на ARI и на `test_at_K`.

## Порядок запуска

```bash
./scripts/run_reviewer.sh synthetic   # B0 + C0, ~7 мин на 2 ядрах (проверка: совпасть с файлами в репо)
./scripts/run_reviewer.sh pilot       # B1 + C только на сиде 0, плюс анализ
# прислать results/*_summary.md, логи и время; после ответа:
./scripts/run_reviewer.sh full        # оставшиеся сиды (пилот не пересчитывается) и анализ
./scripts/run_reviewer.sh peptides    # A, на GPU, можно параллельно со всем остальным
```

`WORKERS` — число процессов обучения (по умолчанию ядра − 1; каждый процесс torch в один поток). Фильтры для дробления сетки: `RV_DEPTHS=8,16`, `RV_SEEDS=0,1`, `RV_LAMS=0,0.01`, `RV_VARIANTS=orth,res`, `RV_GROUPS=E6b:heterophilous,E7:sparse_cross`.

Оценка по времени. Одна тренировка `fit` при K = 16 на CSBM занимает около 3 с на одно ядро (ранняя остановка примерно на 60-й эпохе), время растёт линейно по K. Отсюда полный B1 — порядка 5 ядро-часов, полный C — порядка 8, а пилот — пятая часть от каждого. Если эпох окажется больше (на других задачах ранняя остановка срабатывает позже), выйдет до 2–3 раз дольше. Основное время уходит на K = 64; если поджимает, первым делом урезать `RV_DEPTHS=8,16,32`. Точную цифру даст пилот.

B0 и C0 уже посчитаны (`results/*_synthetic.json` и логи в репозитории). `./scripts/run_reviewer.sh synthetic` пересчитывает их за ~7 мин на 2 ядрах — это заодно проверка воспроизводимости: числа должны совпасть.

## Запуск на кластере HSE (cHARISMa, Slurm)

Всё для кластера лежит в `scripts/hpc/`. Правила кластера, которые здесь учтены:
- **На login-узле не считать.** Там только `git`, окружение и скачивание данных; smoke-тест идёт на `-p test`.
- **На вычислительных узлах нет интернета.**
- **Не использовать `--mem` и `--exclusive`.**
- **Задачу с загрузкой CPU ниже 10% снимают.** Поэтому обучение занимает весь узел type_d (48 процессов на 48 ядрах), а число потоков берётся из `$SLURM_CPUS_PER_TASK`, а не из числа ядер узла.
- **В последний рабочий день месяца — обслуживание.** Задачи перезапускаются с нуля, но всё возобновляемо: сделанное пропускается.

**1. Один раз, на login-узле** (`ssh hse-hpc`):

```bash
mp                                    # номер проекта для -A, например proj_XXXX
git clone https://github.com/arslan-yam/gnn.git ~/gnn && cd ~/gnn
git checkout reviewer-checks          # если ветку ещё не влили в main
scripts/hpc/setup_env.sh              # conda env "gnn": Python 3.12 (обязательно, не 3.11), torch CPU
scripts/hpc/setup_env.sh gpu          # conda env "gnn-gpu": torch под CUDA 12.6 для V100 (только для A)
scripts/hpc/fetch_peptides.sh         # только для A: Peptides-func + проверка SHA-256
```

Если Dropbox с кластера не открывается: скачать `peptidesfunc.zip` у себя, скопировать в `~/gnn/data/raw/peptides_func/` через `scp` и снова запустить `fetch_peptides.sh` — он только распакует и проверит.

**2. Отправка задач:**

```bash
scripts/hpc/submit.sh proj_XXXX pilot      # smoke (-p test) -> B0+C0, B1, C на сиде 0 -> анализ
scripts/hpc/submit.sh proj_XXXX full       # то же на всех сидах; готовое из пилота пропускается
scripts/hpc/submit.sh proj_XXXX peptides   # проверка GPU -> A на V100; можно сразу, параллельно с B/C
```

| Задача | Ресурсы | Что делает |
|---|---|---|
| `smoke.sbatch` | `-p test`, 4 ядра, 30 мин | мини-прогон B и C (`*_smoke`-файлы) |
| `synthetic.sbatch` | type_d, 8 ядер | B0 + C0 в `results/*_synthetic_hpc.json` |
| `train_b.sbatch`, `train_c.sbatch` | type_d, 48 ядер, до 24 ч | обучение B1 и C |
| `analyze.sbatch` | type_d, 8 ядер, до 24 ч | прогон до 4000 слоёв, сводки `results/*_summary.{csv,md}` |
| `gpu_check.sbatch` | V100, 15 мин | работает ли torch на V100 (sm_70); на месте ли данные Peptides |
| `peptides.sbatch` | V100, 4 ядра, до 3 сут | A |

Следить: `squeue -u $USER`, `sacct -u $USER -S today --format=JobID,JobName%20,State,Elapsed,NodeList`; вывод задач — в `logs/`, подробные логи — в `results/log_*.txt`.

**Если что-то упало:**
- **Упало обучение (TIMEOUT, обслуживание, сигнал 9).** `analyze` останется в `PD (DependencyNeverSatisfied)`. Сделать `scancel` для него, потом `sbatch -A proj_XXXX --export=ALL,PILOT=0 scripts/hpc/train_b.sbatch` (или `train_c`): продолжит с места остановки. Затем `sbatch -A proj_XXXX scripts/hpc/analyze.sbatch`.
- **Упал `gpu_check`** (в логе нет `sm_70` или ошибка CUDA). В `setup_env.sh` заменить `cu126` на `cu118` и пересоздать env: `conda env remove -n gnn-gpu`, потом `scripts/hpc/setup_env.sh gpu`. Если и это не поможет, A можно гнать на CPU: в `peptides.sbatch` убрать строки с `--gpus` и `--constraint`, поставить `-c 16`, `E8_DEVICE=cpu` и `GNN_ENV=gnn`. Так дольше, но тоже работает.
- **Проверка воспроизводимости B0/C0.** Значения ARI в `*_synthetic_hpc.json` должны совпасть с закоммиченными `*_synthetic.json`:

```bash
python3 - <<'PY'
import json
for n in ("layerwise", "value"):
    a = json.load(open(f"results/{n}_synthetic.json"))["rows"]
    b = json.load(open(f"results/{n}_synthetic_hpc.json"))["rows"]
    bad = sum(abs(ra[k] - rb.get(k, 9)) > 1e-9 for ra, rb in zip(a, b) for k in ra if k.endswith("_ari"))
    print(n, len(a), "rows,", len(b), "on the cluster,", bad, "ARI values differ")
PY
```

**3. Забрать результаты** (на своём компьютере). Задачи A меняют закоммиченные файлы (`results/real_E8_peptides.jsonl`, `paper/tables/`), поэтому перед `git pull` на кластере их нужно сначала забрать:

```bash
rsync -av --partial --timeout=60 hse-hpc:gnn/results/ results/
```

## Что вернуть

1. `results/` — только новые файлы, архивом с SHA-256:
   - `layerwise_synthetic.json`, `layerwise_train.json`, `layerwise_trained.json`, `layerwise_summary.{csv,md}`;
   - `value_synthetic.json`, `value_train.json`, `value_trained.json`, `value_summary.{csv,md}`;
   - `real_E8_peptides.jsonl`;
   - все `log_*` от этих прогонов.
2. Отдельным архивом — `results/layerwise_states/` и `results/value_states/` (на них можно перегнать анализ без переобучения).
3. `env.txt` и короткий отчёт: железо, время на каждый шаг, все отступления от этой инструкции, что выглядело странно.

Каждый JSON содержит `meta` с хешем коммита и именем машины, строки обучения — время и устройство.

Вопросы по теории и по тому, что считать правильным ответом, — к Ирине.
