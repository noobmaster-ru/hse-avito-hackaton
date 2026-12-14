"""Build a private Colab notebook. Embedded data are never executed."""

import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path
from replay import prepare, encoded, HERE

STUDY = HERE.parent / "study"
TEMPLATE = json.loads((STUDY / "Qwen_TrickyBugs_train_T4.ipynb").read_text())


def source(index):
    return "".join(TEMPLATE["cells"][index]["source"])


def cell(text, kind="code"):
    if kind == "code":
        compile(text, "colab", "exec")
    cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    return cell


def payload(data):
    cells = [cell("import base64, lzma\nblob_parts=[]")]
    packed = base64.b64encode(lzma.compress(data)).decode()
    for i in range(0, len(packed), 400000):
        cells.append(
            cell(
                "# @title Данные · блок "
                + str(i // 400000 + 1)
                + "\nblob_parts.append("
                + repr(packed[i : i + 400000])
                + ")\n"
            )
        )
    cells.append(
        cell(
            "blob=lzma.decompress(base64.b64decode(''.join(blob_parts)))\n"
            f"assert hashlib.sha256(blob).hexdigest()=={hashlib.sha256(data).hexdigest()!r}\n"
            "del blob_parts"
        )
    )
    return cells


def init(name):
    setup = source(2).split("raw = Path")[0].replace("hse-trickybugs-sft/qwen3b-new-training", name)
    setup += (
        "from huggingface_hub import snapshot_download\nmodel_id ="
        + source(2).split("model_id =", 1)[1].split("for dataset, rev")[0]
    )
    setup += "model_dir =" + source(2).split("model_dir =", 1)[1]
    helper = source(4).split("folder=Path")[0] + "\n" + source(9).split("def encode_target")[0]
    return [cell(setup), cell(helper)]


def sampler():
    return (
        source(15)
        .split("import gzip")[0]
        .replace("assert len(cf_prompts)>0 and info['steps']==len(train)", "")
        .replace("sampler='sorted", "prompt_version='v2',sampler='sorted")
    )


def test_payload(verified):
    prompts = prepare(verified)[2]
    return payload(json.dumps(prompts, ensure_ascii=False).encode()) + [
        cell("""
cohorts=json.loads(blob)
for ds,rs in cohorts.items():
    write_rows(root/ds/'test_prompts.jsonl',rs)
    assert all(len(prompt_ids(r['messages']))+max_new<=context for r in rs)
""")
    ]


def save(cells, path):
    if path.resolve().is_relative_to(HERE.parents[3]):
        raise ValueError("Keep the notebook with data outside Git")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
    }
    path.write_text(
        json.dumps(dict(nbformat=4, nbformat_minor=0, cells=cells, metadata=metadata), ensure_ascii=False)
    )


def build(verified, out):
    cells = [
        cell(
            "# Повтор V2 на 75 программах\n\nСравнение базы и LoRA шага 175 с обновлённым запросом. Только генерация текста, без исполнения решений. Выберите T4 и запустите все ячейки. Архив ответов сохранится после последнего шага.",
            "markdown",
        )
    ]
    cells += init("vmk-v2-replay") + test_payload(verified)
    files = {p.name: base64.b64encode(p.read_bytes()).decode() for p in (STUDY / "adapter").glob("adapter_*")}
    cells += payload(json.dumps(files).encode())
    cells += [
        cell("""
best_dir.mkdir(parents=True,exist_ok=True)
for name,encoded in json.loads(blob).items():
    assert name in ['adapter_config.json','adapter_model.safetensors']
    (best_dir/name).write_bytes(base64.b64decode(encoded))
info=dict(adapter_sha256=checksum(best_dir/'adapter_model.safetensors'))
assert info['adapter_sha256']=='8b6881bb8b7ae7afe0a8a3f7db3faa5be89d7e6bd98436b0ae8c19c1faa63b16'
tuned=PeftModel.from_pretrained(fresh_base(),best_dir).eval()
"""),
        cell(sampler()),
        cell("""
for ds,rs in cohorts.items():
    for arm in ['base','adapter']:
        collect(ds,rs,arm)
archive=shutil.make_archive('/content/vmk-replay-v2','zip',str(root/'samples'))
print('V2 готово',checksum(archive))
colab_files.download(archive)
"""),
    ]
    save(cells, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("verified", type=Path)
    cli.add_argument("out", type=Path)
    build(**vars(cli.parse_args()))
