# HSE × Avito Hack Contest · поиск контрпримеров

**3-е место, команда ВМК МГУ.** На закрытом этапе агент нашёл контрпримеры для **10 из 25 задач**. После хакатона мы отдельно проверили, можно ли научить небольшую модель находить ошибки в Python-решениях без инструментов.

## Агент на хакатоне

Qwen3-Coder-Next с фиксированными весами предлагала входы, сравнивала результаты программ в Linux-песочнице и уточняла поиск. У Basic и Full было три инструмента — `test_input`, `run_generator` и `verify_candidates`. Full дополнительно получал примеры и мог начинать новый эпизод с фокусом на конкретном решении.

В [отдельном сравнении на 10 задачах](https://github.com/noobmaster-ru/hse-avito-hackaton/blob/1a41bb2b8174ae4550911def13df468eacdb67aa/reports/defense-ablation-rerun-20261129-JSsDfE/README.md) оба агента решили 6 задач. Full сделал 129 запросов к модели, Basic — 260.

[Запуск агента](hse-agent-v3/README.md) · [Инструменты и архитектура](hse-agent-v3/docs/ARCHITECTURE.md) · [Метрики](hse-agent-v3/docs/EXPERIMENTS.md) · [Трассировка](deploy/README.md)

## Дообучение Qwen2.5-Coder-3B-Instruct

В Colab на Tesla T4 дообучили модель выдавать один тест по условию и ошибочному коду. Взяли 354 примера TrickyBugs и разделили выборки по задачам. Через QLoRA обучили 409 600 параметров в последних восьми блоках. На шаге 175 из 354 получили минимальный validation NLL. На 39 отложенных программах NLL известных контрпримеров снизился с 3,387 до 2,650.

[Блокнот Colab](https://colab.research.google.com/github/noobmaster-ru/hse-avito-hackaton/blob/main/hse-agent-v3/experiments/counterexample_sft/study/Qwen_TrickyBugs_train_T4.ipynb) · [Адаптер и лицензия](hse-agent-v3/experiments/counterexample_sft/study/adapter) · [Данные и воспроизведение](hse-agent-v3/experiments/counterexample_sft/README.md)

## Сравнение моделей без инструментов

Каждая модель получила одни и те же 75 программ и по пять попыток без обратной связи. **Success@k** показывает, для скольких программ среди первых k попыток нашёлся допустимый вход, на котором программа штатно завершилась и выдала неверный ответ. Недопустимый вход расходует попытку.

| Модель | Success@1 | Success@5 | AtCoder @5 | Codeforces @5 | Допустимые входы |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-3B-Instruct | 1/75 | 16/75 · 21,3% | 12/48 | 4/27 | 221/375 |
| **Та же модель + QLoRA** | **4/75** | **20/75 · 26,7%** | **16/48** | 4/27 | 186/375 |
| Qwen3-Coder-Next через OpenRouter | 1/75 | 6/75 · 8,0% | 1/48 | **5/27** | **286/375** |

Весь прирост адаптера относительно базы пришёлся на AtCoder. На Codeforces переноса выигрыша не увидели. Qwen3-Coder-Next чаще соблюдала формат, но на 19 из 48 программ AtCoder пять раз выдала один и тот же тест. Результаты относятся к этому набору задач и режиму генерации.

[Подробный отчёт](hse-agent-v3/experiments/counterexample_sft/study/REPORT.md) · [Разбор для интервью](hse-agent-v3/experiments/counterexample_sft/study/INTERVIEW.md) · [Вердикты по 1 260 попыткам](hse-agent-v3/experiments/counterexample_sft/study/attempts.csv)

Для проверки метрик из корня репозитория достаточно Python 3.10+ без GPU и API-ключа.

```bash
python3 hse-agent-v3/experiments/counterexample_sft/study/analyze.py --check
```
