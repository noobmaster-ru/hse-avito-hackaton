# Дообучение Qwen на контрпримерах AtCoder и проверка на Codeforces

## Третий эксперимент

[Один блок QKVO против трёх](phase3/README.md) · [Независимая выборка и обучение](phase3/REPRODUCE.md) · [Веса и журналы](phase3/results)

На 89 новых программах Success@5 составил 47/89 для одного блока и 46/89 для трёх. Базовая 3B нашла 34 контрпримера к разным программам. Для проверки запустите из корня репозитория `python3 -B hse-agent-v3/experiments/counterexample_sft/phase3/depth_metrics.py`.

## Второй эксперимент

[Сравнение пяти вариантов по 1 875 ответам](phase2/REPORT.md) · [Подготовка CodeContests+, LoRA и GRPO](phase2/README.md) · [Веса и журналы](phase2/results) · [Интеграция с агентом](../../docs/EXPERIMENTS.md#локальная-qwen-с-lora)

Для проверки обоих адаптеров, истории обучения и метрик по сохранённым вердиктам выполните из корня репозитория `python3 -B hse-agent-v3/experiments/counterexample_sft/phase2/check.py`.

## Первый эксперимент

[Результаты по 1 260 попыткам](study/REPORT.md) · [Интервью](study/INTERVIEW.md) · [Веса](study/adapter) · [Исходный цикл обучения с исправленной выгрузкой](study/Qwen_TrickyBugs_train_T4.ipynb)

В опубликованном запуске использовались T4, QLoRA и TrickyBugs. Код ниже также описывает другие доступные режимы. Метрики по 75 программам можно проверить на CPU из корня репозитория.

```bash
python3 hse-agent-v3/experiments/counterexample_sft/study/analyze.py --check
```

Команда работает с хешами попыток и вердиктами. Для неё не нужны исходники участников, API или Docker. Колонки в выводе — число программ с Success@1, Success@5, Valid@1, Valid@5 и число допустимых попыток.

Модель получает условие олимпиадной задачи и исходник ошибочного Python-решения. Она генерирует входные данные для этой программы. Основной эксперимент использует опубликованные контрпримеры TrickyBugs для обучения и отложенные задачи двух площадок для оценки. Судья засчитывает Wrong Answer, если вход допустим, программа завершилась с кодом 0 и её вывод расходится с правильным ответом.

В эксперименте используется открытая Qwen2.5-Coder-3B-Instruct, ревизия `488639f1ff808d1d3d0ba301aef8c11461451ec5`. Хакатонный харнес использовал маршрут Qwen3-Coder-Next. Для Colab предусмотрен CUDA-бэкенд на PyTorch, bitsandbytes NF4 и PEFT. Для Apple Silicon доступен отдельный MLX-бэкенд. В каждой оценке обе модели должны использовать один бэкенд.

## TrickyBugs → QLoRA → Codeforces

Это основной маршрут для обучения на уже опубликованных контрпримерах. В [TrickyBugs v2](https://zenodo.org/records/10252289)
авторы связали каждый дополнительный тест с конкретными ошибочными решениями посредством `test_program_mapping`.
Обучающий промпт содержит условие и исходник одного Python-решения. Цель содержит точный stdin из файла авторов.
При нескольких подходящих входах выбирается самый короткий по числу байтов с детерминированным разрешением равенства.
В манифесте этот источник отмечен как авторская разметка. Фактический результат исполнения для метрик измеряется отдельно.

Из корня репозитория можно собрать один ноутбук со всеми исходниками:

```sh
python3 hse-agent-v3/experiments/counterexample_sft/bundle.py --colab /tmp/TrickyBugs_Qwen_Colab.ipynb
```

Добавь `--storage runtime`, чтобы использовать временный диск Colab. В конце последняя ячейка скачает ZIP с замороженными выборками, лучшим адаптером, метриками, журналом и архивом судьи. Сохрани этот ZIP до сброса среды. Значение по умолчанию `--storage drive` сохраняет промежуточные файлы в Google Диске.

Загрузи этот файл через «Файл → Загрузить блокнот» в [Google Colab](https://colab.research.google.com/).
Для полного запуска выбери NVIDIA GPU, оставь `MODE = "full"` и выполни все ячейки. Режим `data_only` на CPU заранее
сохраняет выборки. Ноутбук сам загружает релиз Zenodo (около 1,6 ГБ), сверяет опубликованную сумму MD5, извлекает нужные
файлы и фиксирует SHA-256. Тексты и исходники участников читаются как данные; конкурсные программы исполняются
только на выделенном Linux-судье. Исходная версия ноутбука без встроенного архива находится в [trickybugs_colab.ipynb](trickybugs_colab.ipynb).

- **Разбиение.** Задачи AtCoder распределяются по ID с фиксированным seed, совпадающие условия остаются вместе.
  Предварительно выбраны восемь задач с независимой проверкой, их решения зарезервированы для test. Дополнительные задачи
  дополняют test приблизительно до 15% исходных задач, ещё примерно 15% предназначены для validation, остальные для train.
  При пересечении исходников сохраняется один пример. Короткий опубликованный ответ нужен для SFT и дополнительного измерения NLL.
  Отбор запросов на генерацию учитывает только промпт и заранее заданный лимит примеров на задачу.
- **Перенос.** Берём подвыборку [TestCase-Eval](https://github.com/FlowRays/TestCase-Eval) с шестью задачами Codeforces:
  2031A, 2037A, 2044C, 2049A, 2051A, 2051B. Выбор требует Python 3/PyPy 3 и вердикта Wrong Answer на тесте после первого.
  Проверяются публичные примеры и совпадения исходников с выборками AtCoder. Ревизии источников, отсев, итоговое число задач и
  решений сохраняются в `codeforces/manifest.json`. Сравнение характеризует эту подвыборку. Полный официальный Task 2 включает и другие языки.
- **Вклад исходника.** На Codeforces есть третий режим `adapter_statement_only`. Флаг `cuda_run.py generate --statement-only`
  убирает из пользовательского сообщения решение и его заголовок. Системная инструкция, пары, адаптер, seed и бюджет остаются общими.
  В Colab сравниваем допустимость входов. На Linux передаём `benchmark_score.py execute` дополнительный аргумент
  `--statement-only codeforces/adapter_statement_only.jsonl`. Судья показывает разницу Success@5 в процентных пунктах
  между режимами с кодом и без него, а также число решений, на которых успешен только один из режимов.
- **Обучение.** Два пробных обновления проверяют маску и сохранение, затем основная серия делает один проход по train.
  Конфигурация и журнал содержат имена метрик, число параметров LoRA, размеры выборок, значения train/validation loss,
  шаг выбранного чекпойнта и хеш адаптера. Рабочие результаты лежат в `MyDrive/hse-trickybugs-sft/<RUN_NAME>/`.
  Данные и контрольные точки генерации сохраняются на Диске. Прерванное обучение оставляет логи и при повторном запуске начинается новой попыткой.
- **Оценка в Colab.** Базовая модель и адаптер получают одинаковые замороженные запросы и по пять попыток с одинаковыми seed.
  Считаем NLL на одном зафиксированном авторском входе для отложенных пар, где цель поместилась в бюджет, с учётом EOS.
  Отдельно считаем долю пар с байтовым совпадением с любым опубликованным входом (#1 / хотя бы один из пяти). Для другого
  сгенерированного входа результат остаётся неизвестным до исполнения.
- **Допустимость входа и перенос в Colab.** После генераций команда `python input_validity.py --run-dir <каталог запуска>`
  сохраняет `input-validity.json`. Для каждой площадки указаны охват валидаторов по задачам и парам, процент входов,
  прошедших проверку канонического формата и ограничений, и доля пар с допустимым входом с первой попытки или за пять.
  В знаменатели этих трёх метрик входят только покрытые пары. Для подтверждения ошибки решения требуется Linux-судья.
- **Оценка на Linux.** Архив `judge-inputs.tar.gz` содержит исходники и обе серии генераций. Команды для VM приведены
  в последней ячейке ноутбука, пример создания VM на Mac приведён ниже. Судья подтверждает неверный ответ при нормальном
  завершении на допустимом входе. Каждый отчёт содержит знаменатель, исключения, число проверенных пар, Success@1,
  Success@5 и долю допустимых входов. При сбое инфраструктуры показатели остаются открытыми до повтора.
  В отчёте AtCoder видна доля общего holdout, покрытая выбранными оракулами; результаты Codeforces идут в отдельный отчёт.

### Команды подготовки без Colab

В окружении Python 3.11+ с transformers, huggingface-hub и pyarrow, из каталога эксперимента:

```sh
python trickybugs.py --source "$D/TrickyBugs.zip" --out "$D/atcoder" --test-per-problem 4
python external_eval.py --trickybugs-dir "$D/atcoder" --out "$D/codeforces" --per-problem 5
```

Инвентарь, выборки и результаты хранятся вне репозитория. Схема источника и пример разметки находятся в [репозитории TrickyBugs](https://github.com/RinCloud/TrickyBugs).

## Исходный пилот DeepMind CodeContests

В исходном пилоте обучающие пары собираются из [DeepMind CodeContests](https://huggingface.co/datasets/deepmind/code_contests). В выборку входят решения, которые проходят все публичные примеры и дают подтверждённый неверный ответ на другом допустимом входе.

Открой `counterexample_sft_colab.ipynb` через **Файл → Загрузить блокнот** в [Colab](https://colab.research.google.com/). Понадобятся архив исходников `sft_code.zip`, Google Диск для промежуточных результатов и отдельная Linux-VM для судьи. GPU для судьи не требуется.

1. В первой ячейке оставь `PHASE = "inventory"` и `RUN = "pilot-01"`. Запусти все ячейки в обычной среде CPU. Выбери `sft_code.zip` при первом запросе. Ноутбук скачает два официальных шарда, проверит условия и ожидаемые ответы и сохранит `MyDrive/hse-counterexample-sft/pilot-01/inventory.tar.gz`.
2. Выполни раздел «Проверка решений» в Linux-VM. Помести полученный `mine.tar.gz` в `MyDrive/hse-counterexample-sft/`. Архив содержит каталог `mine/` с наблюдениями.
3. В Colab выбери **Среда выполнения → Сменить среду выполнения → GPU**, затем `PHASE = "training"` и прежний `RUN`. Запусти все ячейки. Базовая генерация выполняется первой. За ней идут два пробных шага, основной проход по train и генерация с сохранённым адаптером. Выделение GPU зависит от доступности. [Ограничения Colab](https://research.google.com/colaboratory/faq.html#resource-limits)
4. Верни `pilot-01/to-score.tar.gz` в ту же Linux-VM и выполни раздел «Оценка». Адаптер доступен на Диске в `pilot-01/training/best/`, логи — в `pilot-01/training/steps.jsonl`. После разрыва сессии Colab завершённую генерацию можно восстановить с Диска. Частично завершённое обучение требует нового имени запуска.

### Отдельная Linux-VM на Mac

Судья обращается к `/proc` и cgroup контейнеров на самом Linux-хосте. Команды судьи выполняются **внутри VM** от пользователя с правом записи в cgroup. Поставляемый файл `sandbox/packages.lock` закрепляет пакеты для amd64. Для Mac с Apple Silicon можно использовать Lima с x86_64-эмуляцией. Эмуляция замедляет исполнение, поэтому при интерпретации метрик учитывай число таймаутов. Для повторной оценки сохрани ту же VM и собранный образ. [Шаблон rootful Docker](https://lima-vm.io/docs/examples/containers/docker/) · [x86_64 на Apple Silicon](https://lima-vm.io/docs/config/multi-arch/)

На Mac с Homebrew команды ниже создают VM и копируют два архива из текущего каталога.

```sh
brew install lima qemu lima-additional-guestagents
limactl start -y --name=cf-judge --vm-type=qemu --arch=x86_64 --mount-none template:docker-rootful
limactl copy sft_code.zip cf-judge:/tmp/sft_code.zip
limactl copy inventory.tar.gz cf-judge:/tmp/inventory.tar.gz
limactl shell --workdir /tmp cf-judge
```

### Проверка решений

Внутри VM выполни следующие команды. В образе песочницы должны быть точные версии из `packages.lock`. Готовый образ используется и для сбора примеров, и для оценки обеих моделей.

```sh
mkdir -p "$HOME/cf-pilot/code" "$HOME/cf-pilot/data"
cd "$HOME/cf-pilot"
python3 -m zipfile -e /tmp/sft_code.zip code
tar -xzf /tmp/inventory.tar.gz -C data
H="$PWD/code/hse-agent-v3"
E="$H/experiments/counterexample_sft"
D="$PWD/data"
sudo docker build -t hse-agent-v3:1 "$H/sandbox"
(cd "$H" && sudo env V3_DOCKER_TESTS=1 python3 -m unittest discover -s experiments/counterexample_sft -p test_judge.py -v)
sudo python3 "$E/judge.py" mine --tasks "$D/inventory/tasks.jsonl" --out "$D/mine"
(umask 077 && sudo tar -cz -C "$D" mine > /tmp/mine.tar.gz)
```

В терминале Mac скопируй результат командой `limactl copy cf-judge:/tmp/mine.tar.gz ./mine.tar.gz`. При ошибке инфраструктуры повтори `judge.py mine` с тем же каталогом и аргументами. Исходные данные, журнал подтверждения и образ связываются контрольными суммами. При нуле подтверждённых пар в какой-либо выборке подготовка обучения останавливается.

### Оценка

На Mac передай архив из Colab командой `limactl copy to-score.tar.gz cf-judge:/tmp/to-score.tar.gz`. Внутри той же VM выполни команды ниже.

```sh
cd "$HOME/cf-pilot"
E="$PWD/code/hse-agent-v3/experiments/counterexample_sft"
D="$PWD/data"
tar -xzf /tmp/to-score.tar.gz -C "$D"
P="$D/score-input/test_pairs.jsonl"
for arm in base adapter; do
  sudo python3 "$E/judge.py" score --pairs "$P" \
    --candidates "$D/score-input/$arm.jsonl" --out "$D/score-$arm"
done
sudo python3 "$E/report.py" --pairs "$P" --baseline "$D/score-base/scored.jsonl" \
  --adapter "$D/score-adapter/scored.jsonl" --out "$D/report"
cat "$D/report/summary.md"
```

## Выборки и метрики

В пилоте есть валидаторы для 17 Codeforces ID. Инвентарь использует шарды `valid` и `test` ревизии CodeContests `802411c3010cb00d1b05bad57ca77365a3c699d6`. Исходное разбиение сохраняется в provenance. Исследовательские train, validation и test формируются по ID задачи с seed 20261208. Число подходящих задач и подтверждённых ошибочных решений определяется данными и записывается в манифесты. Все результаты относятся к отобранным решениям, для которых судья уже смог подтвердить хотя бы один контрпример. Пилот имеет собственное разбиение и протокол оценки.

Обучение использует LoRA ранга 8, alpha 16, проекции Q и V восьми последних слоёв, один проход по train и контекст 2048 токенов. Лучший чекпойнт выбирается по validation loss. Для обеих моделей фиксируются пять независимых попыток, максимум 256 новых токенов, temperature 0.7, top-p 0.95 и одинаковые seed каждой попытки. Success@1 и Success@5 показывают долю пар с подтверждённым неверным ответом за первую попытку и за любые из первых пяти. Доля допустимых входов считается по всем попыткам. Инфраструктурные сбои должны получить окончательный вердикт перед публикацией метрик. В отчёте приводятся числители, знаменатели и примеры.

## Локальная воспроизводимость

Для повторной сборки небольшого архива выполни команду в корне репозитория. Архив содержит код судьи, его образ, конфигурацию, исходники эксперимента и ноутбук.

```sh
python3 hse-agent-v3/experiments/counterexample_sft/bundle.py --out /tmp/sft_code.zip
```

Синтетические проверки из каталога `hse-agent-v3`:

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s experiments/counterexample_sft -v
```

Для теста чтения Parquet нужен pyarrow, для численной проверки функции потерь — PyTorch. Интеграционный тест судьи включается переменной `V3_DOCKER_TESTS=1` внутри выделенной Linux-VM.

На Mac с доступным Metal можно использовать тот же архив наблюдений и отдельную серию MLX. Команды запускаются из каталога эксперимента в окружении Python 3.11 или 3.12. Переменная `D` указывает на каталог данных вне Git.

```sh
python -m pip install -r requirements-mlx.txt
python prepare_model.py --model-dir "$D/model-mlx"
python prepare_pairs.py --mined-dir "$D/mine" --model-dir "$D/model-mlx" --out "$D/frozen-mlx"
python generate.py --model-dir "$D/model-mlx" --pairs "$D/frozen-mlx/test_prompts.jsonl" --out "$D/base-mlx.jsonl"
python train.py --model-dir "$D/model-mlx" --train "$D/frozen-mlx/train.jsonl" --validation "$D/frozen-mlx/validation.jsonl" --out "$D/smoke-mlx" --smoke
python train.py --model-dir "$D/model-mlx" --train "$D/frozen-mlx/train.jsonl" --validation "$D/frozen-mlx/validation.jsonl" --out "$D/training-mlx"
python generate.py --model-dir "$D/model-mlx" --adapter-dir "$D/training-mlx/best" --pairs "$D/frozen-mlx/test_prompts.jsonl" --out "$D/adapter-mlx.jsonl"
```

## Дополнительная проверка отложенной выборки

Первичная оценка на восьми задачах AtCoder сохраняется в файле input-validity.json. В модуле atcoder_extra.py добавлены ещё девять задач, определённых после обучения по уже зафиксированному тестовому набору. Расширенная проверка не меняет разбиение и не используется для выбора весов. Выполнять её нужно отдельно от исходного подсчёта.

```bash
python3 input_validity.py --run-dir "$RUN" --include-extra
```

Команда сохраняет input-validity-extended.json. Для прогона qwen3b-transfer-01 покрытие вырастает с 28 до 48 решений AtCoder. Подсчёт Codeforces остаётся прежним. Допустимость входа не считается вердиктом Wrong Answer.

На выделенном Linux-сервере для дополнительной оценки AtCoder можно передать benchmark_score.py execute флаг --include-extra с отдельной папкой --out. Дополнительные правила проверяются по опубликованным примерам и учитываются в контрольной сумме судьи. Сохраняйте итоговую выборку после квалификации отдельно. Код решений на Mac и в Colab не исполняется.

## Проверка сохранённой генерации на одноразовой Linux-машине

Владелец репозитория может запустить `counterexample-judge.yml` для конкретного архива этого эксперимента. В `study/frozen.json` зафиксированы SHA-256 исходного ZIP и 14 файлов после подготовки. Большие опубликованные эталонные входы сверяются локально, в пакете остаются их хеши. Все ответы моделей и все проверяемые программы передаются целиком. Запуск принимает только этот набор данных.

```sh
umask 077
WORK=$(mktemp -d)
EXPERIMENT=hse-agent-v3/experiments/counterexample_sft
python3 -B "$EXPERIMENT/hosted_judge.py" pack "$ARCHIVE" "$WORK/event.json"
python3 -B "$EXPERIMENT/hosted_judge.py" verify "$WORK/event.json" "$WORK/verified"
gh api -X POST repos/noobmaster-ru/hse-avito-hackaton/dispatches --input "$WORK/event.json"
```

Событие передаёт сжатые данные GitHub. Оно не шифрует их и предназначено только для открытых бенчмарков. Исключите персональные данные и ключи. Контейнеры запускаются после проверки rootful Docker, cgroup v2 и синтетического теста. Проверяемые программы исполняются только внутри песочницы. В артефакт `verified-verdicts` попадают хеши и результаты проверок. Исходные данные и тексты ответов в Git не добавляются.

## Повторное сравнение с Qwen3-Coder-Next

В опубликованном сравнении используются один оригинальный ZIP повтора Qwen 3B и отдельная группа из 375 генераций через OpenRouter. Исходные архивы содержат данные бенчмарков и в репозитории отсутствуют. Все последующие команды выполняются из корня проекта в том же shell, где заданы `WORK`, `ARCHIVE` и `EXPERIMENT` из предыдущего раздела. Заранее выполните шаги `pack` и `verify` без отправки события, чтобы получить каталог `$WORK/verified`.

Для проверки плана без сетевых обращений выполните

```sh
python3 -B "$EXPERIMENT/openrouter_eval.py" --verified "$WORK/verified" --out "$WORK/next"
```

Опция `--run` отправляет открытые условия и решения провайдеру и расходует баланс. Клиент читает только `OPENROUTER_API_KEY` из окружения или из файла, заданного через `--env-file`. Включён маршрут Parasail BF16 без переключения провайдера и инструментов. Перед каждым запросом, включая повторные, в журнал записывается консервативная оценка расхода по объёму UTF-8 и максимальной длине ответа. При исчерпании бюджета новых запросов не будет. Сохранённые ответы используются повторно. Не переносите журнал между разными экспериментами.

```sh
python3 -B "$EXPERIMENT/openrouter_eval.py" --verified "$WORK/verified" --out "$WORK/next" \
  --run --env-file .env --max-usd 0.25 --workers 8
```

Вызов с `--take 1` ограничивает число новых ответов в данном запуске. При повторном запросе к API байты могут отличаться даже с теми же seed. Сравнить **именно опубликованные** ответы можно при наличии каталога сохранённых генераций этого прогона и исходного ZIP. Для произвольной новой генерации требуется новый проверенный манифест. В `frozen_next.json` зафиксированы четыре файла ответов и метаданных Coder Next. Хеши условий и исходников всегда берутся из исходного `frozen.json`.

```sh
python3 -B "$EXPERIMENT/hosted_judge.py" pack "$WORK/verified" "$WORK/remote-event.json" --next-samples "$WORK/next"
python3 -B "$EXPERIMENT/hosted_judge.py" verify "$WORK/remote-event.json" "$WORK/remote"
```

Для второго события владелец отправляет `remote-event.json` тем же способом, что и первое. Можно также запустить `hosted_judge.py execute` на выделенном Linux-хосте с настроенной песочницей. Передайте путь к JSON события и путь сохранения `verdicts.json`. Команда `workflow_dispatch` проверяет только синтетический пример.

Для сверки первичных данных сохраните два отдельных файла вердиктов под именами `small.json` и `next.json` в рабочем каталоге. Реализация проверяет все SHA-256, пары, seed, проверяемые задачи, вердикты валидатора, эталонные выходы и нормальность завершения. Исходники и тексты ответов в CSV не попадают.

```sh
python3 -B "$EXPERIMENT/verify_study.py" \
  --local "$WORK/verified" --remote "$WORK/remote" \
  --local-verdicts "$WORK/small.json" --remote-verdicts "$WORK/next.json" --out "$WORK/summary"
cp "$EXPERIMENT/study/analyze.py" "$WORK/summary/"
python3 "$WORK/summary/analyze.py"
```
