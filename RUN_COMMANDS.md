# Запуск экспериментов A–C: команды

Короткая шпаргалка. Подробности, что считает каждый эксперимент и что делать при ошибках — в `REVIEWER_EXPERIMENTS.md`.
Вместо `proj_XXXX` подставить номер проекта на кластере (команда `mp`).

## 1. Один раз, на login-узле кластера

```bash
ssh hse-hpc
mp                                   # номер проекта -> proj_XXXX
git clone https://github.com/arslan-yam/gnn.git ~/gnn
cd ~/gnn
git checkout reviewer-checks         # если ветку ещё не влили в main
scripts/hpc/setup_env.sh             # env "gnn" (Python 3.12, torch CPU) — для B и C
scripts/hpc/setup_env.sh gpu         # env "gnn-gpu" (torch под V100) — только для A
scripts/hpc/fetch_peptides.sh        # данные Peptides + проверка SHA-256 — только для A
```

## 2. Запуск

```bash
cd ~/gnn
scripts/hpc/submit.sh proj_XXXX pilot      # smoke -> синтетика + B и C на сиде 0 -> анализ
scripts/hpc/submit.sh proj_XXXX peptides   # проверка GPU -> A (Peptides, сиды 1 и 2); можно сразу, параллельно
```

Когда пилот закончится и цифры нормальные:

```bash
scripts/hpc/submit.sh proj_XXXX full       # все сиды; готовое из пилота пропускается
```

Peptides отправлять так, чтобы прогон закончился до обслуживания в последний рабочий день месяца.
Остальное возобновляемое и перезапуск переживает.

## 3. Следить

```bash
squeue -u $USER                                                  # что в очереди и что идёт
sacct -u $USER -S today --format=JobID,JobName%20,State,Elapsed  # что закончилось и как
tail -20 logs/gnn-*.out                                          # вывод задач
tail -20 results/log_layerwise_train.txt results/log_value_train.txt
cat results/layerwise_summary.md results/value_summary.md        # итоговые таблицы после анализа
```

## 4. Если что-то упало

```bash
scancel <id_analyze>                                                  # если analyze висит в DependencyNeverSatisfied
sbatch -A proj_XXXX --export=ALL,PILOT=0 scripts/hpc/train_b.sbatch   # продолжит с места остановки (то же для train_c)
sbatch -A proj_XXXX scripts/hpc/analyze.sbatch
```

## 5. Забрать результаты (на своём компьютере)

```bash
rsync -av --partial --timeout=60 hse-hpc:gnn/results/ results/
```

## Без кластера, на любой машине (из корня репозитория)

```bash
./scripts/run_reviewer.sh synthetic   # B0 + C0, ~7 мин
./scripts/run_reviewer.sh pilot       # B и C на сиде 0 + анализ
./scripts/run_reviewer.sh full        # все сиды
./scripts/run_reviewer.sh peptides    # A (GPU, если есть)
```
