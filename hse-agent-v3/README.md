# Запуск универсального харнеса

Для одной задачи нужны условие, эталон и хотя бы одно проверяемое решение. После квалификации сгенерированного контракта харнес проверяет каждый новый допустимый вход на открытых вариантах. Подтверждённый вход сохраняется вместе с исходниками, вердиктом и данными повторного исполнения.

## Среда и данные

Требуются Python 3.10+, Linux, локальный rootful Docker с доступом к cgroup v2 (контроллеры cpu, memory и pids) и образ песочницы. Команды ниже выполняются из `hse-agent-v3/`. Образ можно подготовить командой `docker build -t hse-agent-v3:1 sandbox`. Запуски из другого каталога поддерживаются по абсолютному пути к `run-harness.sh`.

```text
dataset/
  sample/
    statement.md
    sample-correct.py
    sample-one.cpp
    sample-two.py
```

Поддерживаются UTF-8 и расширения `.cpp`, `.py`. Каталог задачи и суффиксы вариантов состоят из ASCII-букв, цифр, дефиса и подчёркивания. Условие содержит однозначные метаданные CPU и памяти. Например, `Time limit: 1 second` и `Memory limit: 64 MiB`. Поддерживаются также русские заголовки и совмещённые строки лимитов архивного формата. Отсутствующие, нулевые или конфликтующие значения вызывают ошибку загрузки.

## Чистый поиск

```sh
./run-harness.sh --dataset /data/problems --llm hse-coder-next \
  --runs-dir /data/runs --max-calls 100 --shared-cases 200 \
  --target-cases 50 --task-seconds 600
```

CLI печатает `run_id` и путь к `result.json` до поиска. Без фильтра в план входят все каталоги задач с `statement.md`. Можно выбрать `--tasks sample` либо `--submissions sample-one sample-two`. Новая команда всегда создаёт новый каталог. Первый физический запрос предлагает регистрацию контракта и чтение общей процедуры.

Указывайте один маршрут. `hse-coder-next` использует прямой TLS к HSE и ключ `/etc/codehacker/hse-team.key` с правами 0600. `openrouter-coder-next` использует ключ `OPENROUTER_API_KEY` либо `/etc/codehacker/openrouter.key` и настроенный TCP-туннель `127.0.0.1:18443` к TLS-сервису OpenRouter. Исчерпание квоты завершает пакет. Для отдельных проверок транспорта предусмотрен двухходовый синтетический `--smoke --llm <маршрут>`.

## Конфигурация и результат

`--config` принимает частичный JSON по схеме config.json. Эффективные настройки лежат в `<run>/config.json`, бюджеты и состав пакета в `<run>/result.json`. По умолчанию temperature 0.3, max_tokens 4096, таймаут HTTP 120 с, до двух повторов и интервал между началами запросов 2 с. Все повторы расходуют общий лимит. Семантику сравнения задаёт замороженный контракт. Песочница ограничивает вход и stdout 10 000 000 байт, stderr 1 000 000 байт. Ограничения JSON-обмена helper приведены в архитектуре. Langfuse опционален, локальный журнал ведётся всегда. [Настройка трассировки](../deploy/README.md)

В `result.json` поля `planned_pairs`, `processed_pairs`, `coverage` и `local_hsr` описывают весь план. Статус `verified` сопровождается пометкой `locally_verified_under_generated_contract`. `external_hsr` остаётся null при отсутствии отдельного оценщика. Завершившийся без инфраструктурной ошибки поиск может получить `inconclusive` и код выхода 0. Ошибки выполнения дают 1, ошибки CLI — 2, обработанная отмена — 130.

## Replay и тесты

Подставьте каталог, который напечатал поиск, и новый путь для результатов аудита.

```sh
python3 -I acceptance/recheck_harness.py --run /data/runs/RUN_ID \
  --dataset /data/problems --out /data/audits/RUN_ID
python3 -m unittest discover -s tests -v
V3_DOCKER_TESTS=1 python3 -m unittest discover -s tests -v
```

Аудит воспроизводит сохранённые подтверждённые входы с нулём обращений к модели. Для изменившейся редакции начните отдельный чистый поиск. Третья команда предназначена для Linux с готовым образом.

[Архитектура и инструменты](docs/ARCHITECTURE.md) · [Артефакты и независимая оценка](docs/EXPERIMENTS.md)

[Дообучение 3B в Colab](experiments/counterexample_sft/README.md) · [Сравнение с Qwen3-Coder-Next без инструментов](experiments/counterexample_sft/study/REPORT.md)

## Локальный агент с LoRA

Экспериментальный профиль `--llm local-qwen3b` рассчитан на одну Qwen2.5-Coder-3B-Instruct с адаптером. Выбранная модель ведёт весь поиск. У сервера также есть режимы `--arm one` и `--arm three` для [адаптеров QKVO](experiments/counterexample_sft/phase3/results). Удалённые маршруты хакатона сохранены. [Подключение адаптера и учёт запросов](docs/EXPERIMENTS.md#локальная-qwen-с-lora).
