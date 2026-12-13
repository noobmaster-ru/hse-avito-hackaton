---
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
library_name: peft
license: qwen-research
---

# QLoRA для генерации контрпримеров

Адаптер дополняет [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/tree/488639f1ff808d1d3d0ba301aef8c11461451ec5). Обучение на TrickyBugs, шаг 175 из 354. Адаптер изменяет проекции запросов и значений в блоках 28–35. Исходные веса базы в комплект не входят. Действуют [Qwen Research License](LICENSE) и [уведомление об изменениях](Notice). Только для некоммерческого использования.

В [блокноте](../Qwen_TrickyBugs_train_T4.ipynb) функция `fresh_base` загружает замороженную базу в NF4. Для сравнения без повторного обучения можно загрузить сохранённый адаптер поверх той же базы. Пример предполагает, что путь задан относительно корня репозитория.

```python
from peft import PeftModel

path = "hse-agent-v3/experiments/counterexample_sft/study/adapter"
model = PeftModel.from_pretrained(fresh_base(), path, is_trainable=False).eval()
with model.disable_adapter():
    baseline = model.generate(**inputs, max_new_tokens=256)
adapted = model.generate(**inputs, max_new_tokens=256)
```

Здесь `inputs` — результат токенизации запроса на GPU. Для воспроизведения пяти попыток с парными случайными числами используется функция `draw_batch` из блокнота.

[Метрики и ограничения](../REPORT.md)
