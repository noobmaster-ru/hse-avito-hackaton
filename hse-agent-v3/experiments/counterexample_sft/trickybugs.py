"""Freeze problem-disjoint Python SFT and evaluation data from TrickyBugs v2."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from urllib.parse import urlsplit
import zipfile

from model_io import CONFIG, fingerprint, prompt_tokens, sha256_file, training_tokens
from prepare_pairs import SYSTEM

SOURCE = "https://zenodo.org/records/10252289"
SPLITS = ("test", "validation", "train")
FILES = ("train", "validation", "test_prompts", "test_pairs", "test_known_targets", "provenance", "exclusions", "source_issues")
META = {"metainfo.json", "problem_description.txt"}
# Long examples are represented by their hashes in scorer exports; raw members stay in the archive.
INLINE_BYTES = 64 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def jsonline(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def file_key(name):
    """Whitelist task files, ignoring the package wrapper and macOS resource forks."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "__MACOSX" in path.parts:
        return None
    for i, part in enumerate(path.parts):
        if not re.fullmatch(r"p[0-9]+", part):
            continue
        rel = path.parts[i + 1:]
        if (len(rel) == 1 and rel[0] in META
                or len(rel) == 3 and rel[:2] == ("buggy_programs", "python") and rel[2].endswith(".py")
                or len(rel) == 2 and rel[0] == "additional_test_cases" and rel[1].endswith((".in", ".out"))):
            if not any(s.startswith(".") for s in rel):
                return Path(part, *rel)
    return None


def copy_member(reader, key, stage):
    dest = stage / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as writer:
        shutil.copyfileobj(reader, writer, 1024 * 1024)


def read_tar(stream, stage):
    # Streaming mode is important for gzip nested in a ZIP. Seeking for each file reinflates it.
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            key = file_key(member.name)
            if key is not None and member.isfile():
                with archive.extractfile(member) as reader:
                    copy_member(reader, key, stage)


@contextmanager
def source_tasks(source, scratch):
    """Use an extracted tree directly or stage just the required members of the release."""
    source = source.resolve(strict=True)
    if source.is_dir():
        yield sorted(p.parent for p in source.rglob("metainfo.json")
                     if re.fullmatch(r"p\d+", p.parent.name) and "__MACOSX" not in p.parts)
        return
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        stage = Path(work)
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as outer:
                nested = [i for i in outer.infolist() if PurePosixPath(i.filename).name == "problems.tar.gz"
                          and "__MACOSX" not in PurePosixPath(i.filename).parts]
                if len(nested) > 1:
                    raise ValueError("Multiple problems.tar.gz members in release ZIP")
                if nested:
                    with outer.open(nested[0]) as stream:
                        read_tar(stream, stage)
                else:
                    for member in outer.infolist():
                        key = file_key(member.filename)
                        if key is not None and not member.is_dir():
                            with outer.open(member) as reader:
                                copy_member(reader, key, stage)
        else:
            with source.open("rb") as stream:
                read_tar(stream, stage)
        yield sorted(p for p in stage.iterdir() if p.is_dir())


def atcoder_slug(url):
    parsed = urlsplit(url)
    match = re.fullmatch(r"/contests/[\w-]+/tasks/([\w-]+)/?", parsed.path)
    if parsed.hostname not in {"atcoder.jp", "www.atcoder.jp"} or not match:
        # Some older statements use the historical <contest>.contest.atcoder.jp/tasks/<id> form.
        match = re.fullmatch(r"/tasks/([\w-]+)/?", parsed.path)
        if not ((parsed.hostname or "").endswith(".contest.atcoder.jp") and match):
            raise ValueError(f"Unrecognized AtCoder task URL: {url}")
    return match[1]


def collect_tasks(dirs):
    tasks = {}
    counts = Counter()
    for folder in dirs:
        codes = sorted((folder / "buggy_programs/python").glob("*.py"))
        if not codes:
            counts["tasks_without_python"] += 1
            continue
        meta_bytes = (folder / "metainfo.json").read_bytes()
        meta = json.loads(meta_bytes)
        url = meta.get("URL") or meta["url"]
        slug = atcoder_slug(url)
        statement_bytes = (folder / "problem_description.txt").read_bytes()
        statement = statement_bytes.decode("utf-8-sig")
        if not statement.strip():
            raise ValueError(f"Empty statement: {folder.name}")
        mapped = defaultdict(set)
        name_to_code = {p.name: p for p in codes}
        for name, members in meta["test_program_mapping"].items():
            if (not isinstance(name, str) or name != PurePosixPath(name).name
                    or not name.endswith(".in") or not isinstance(members, list)):
                raise ValueError(f"Invalid test_program_mapping in {folder.name}")
            for member in members:
                if not isinstance(member, str):
                    raise ValueError(f"Invalid source name in {folder.name}/{name}")
                if member in name_to_code:
                    mapped[member].add(name)
                elif member.endswith(".py"):
                    raise ValueError(f"Mapped Python file missing in {folder.name}: {member}")
        counts["python_files"] += len(codes)
        counts["unmapped_python_files"] += len(codes) - len(mapped)
        if not mapped:
            continue
        if slug in tasks:
            raise ValueError(f"Duplicate AtCoder task: {slug}")
        tasks[slug] = {"slug": slug, "folder": folder, "url": url, "statement": statement,
                       "statement_sha256": digest(statement_bytes), "meta_sha256": digest(meta_bytes),
                       "mapped": mapped}
    return tasks, counts


def split_tasks(tasks, reserved):
    if len(tasks) < 3:
        raise ValueError(f"Need at least three eligible Python tasks; found {len(tasks)}")
    order = sorted(tasks, key=lambda s: fingerprint([CONFIG["seed"], "trickybugs", s]))
    by_statement = {}
    result = {}
    reserved_set = set(reserved)
    for slug in order:
        # A repeated statement must stay in one split even when the hosting URLs differ.
        key = digest(" ".join(tasks[slug]["statement"].split()).encode())
        by_statement.setdefault(key, []).append(slug)
    groups = list(by_statement.values())
    held = max(1, (15 * len(tasks) + 50) // 100)
    for group in groups:
        if reserved_set.intersection(group):
            result.update(dict.fromkeys(group, "test"))
    for group in groups:
        if group[0] not in result and len(result) < held:
            result.update(dict.fromkeys(group, "test"))
    val_count = 0
    for group in groups:
        if group[0] not in result:
            split = "validation" if val_count < held else "train"
            result.update(dict.fromkeys(group, split))
            if split == "validation":
                val_count += len(group)
    return result


def case_info(folder, name):
    in_path = folder / "additional_test_cases" / name
    out_path = in_path.with_suffix(".out")
    result = {"case": name}
    for path, key in ((in_path, "stdin"), (out_path, "expected")):
        size = path.stat().st_size
        result[key + "_bytes"] = size
        if size <= INLINE_BYTES:
            data = path.read_bytes()
            result[key + "_sha256"] = digest(data)
            # Some published outputs may not be UTF-8, but the byte digest still identifies them.
            try:
                result[key] = data.decode("utf-8")
            except UnicodeDecodeError:
                pass
        else:
            result[key + "_sha256"] = sha256_file(path)
    return result


def target_row(row, folder, cases, tokenizer, max_bytes):
    """Select the smallest fitting mapped input, independent of generator predictions."""
    budget = CONFIG["generation"]["max_tokens"]
    for case in sorted(cases, key=lambda c: (c["stdin_bytes"], c["case"])):
        if max_bytes and case["stdin_bytes"] > max_bytes * budget:
            break
        try:
            target = case.get("stdin")
            if target is None:
                target = (folder / "additional_test_cases" / case["case"]).read_bytes().decode("utf-8")
            messages = row["messages"] + [{"role": "assistant", "content": target}]
            ids, prefix = training_tokens(tokenizer, messages)
        except (ValueError, UnicodeDecodeError):
            continue
        if len(ids) <= CONFIG["context"] and len(ids) - prefix - 1 <= budget:
            return {**row, "messages": messages}, case
    return None, None


def freeze(source, out, tokenizer, *, reserved, test_per_problem=None):
    if test_per_problem is not None and test_per_problem < 1:
        raise ValueError("test_per_problem must be positive")
    out = out.resolve()
    if out.exists() or out.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Choose a fresh output directory outside Git")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = source.resolve(strict=True)
    if source.is_dir() and out.is_relative_to(source):
        raise ValueError("Keep output separate from the input directory")
    # Qwen's byte-level BPE spells every byte with one or more UTF-8 bytes in the vocabulary.
    # This conservative upper bound skips clearly ungeneratable MB-sized inputs during tokenization.
    max_bytes = max((len(t.encode()) for t in tokenizer.get_vocab()), default=0) if hasattr(tokenizer, "get_vocab") else 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "frozen"
        stage.mkdir()
        with source_tasks(source, tmp) as dirs, ExitStack() as stack:
            tasks, counts = collect_tasks(dirs)
            assignment = split_tasks(tasks, reserved)
            streams = {n: stack.enter_context((stage / (n + ".jsonl")).open("w", encoding="utf-8")) for n in FILES}
            by_split = Counter()
            excluded = Counter()
            used_sources = {}
            nll_count = 0
            included_problems = defaultdict(set)
            for slug in sorted(tasks, key=lambda s: (SPLITS.index(assignment[s]), s)):
                task = tasks[slug]
                folder = task["folder"]
                split = assignment[slug]
                cache = {}
                missing = {}
                affected = defaultdict(list)
                for filename, names in task["mapped"].items():
                    for name in names:
                        affected[name].append(filename)
                for name, filenames in sorted(affected.items()):
                    inp = folder / "additional_test_cases" / name
                    absent = [p.name for p in (inp, inp.with_suffix(".out")) if not p.is_file()]
                    if absent:
                        missing[name] = absent
                        counts["incomplete_mapped_cases"] += 1
                        counts["incomplete_case_source_links"] += len(filenames)
                        jsonline(streams["source_issues"], {
                            "problem_id": "atcoder/" + slug, "problem_archive_id": folder.name, "split": split,
                            "reason": "missing_mapped_case_files", "case": name, "missing_files": absent,
                            "source_files": sorted(filenames),
                        })
                files = sorted(task["mapped"])
                if split == "test" and test_per_problem is not None:
                    files.sort(key=lambda name: fingerprint([CONFIG["seed"], slug, name]))
                retained = 0
                for filename in files:
                    names = task["mapped"][filename]
                    source_path = folder / "buggy_programs/python" / filename
                    code_bytes = source_path.read_bytes()
                    code_hash = digest(code_bytes)
                    problem_id = "atcoder/" + slug
                    pid = problem_id + "/" + filename + "-" + code_hash[:16]
                    base = {"pair_id": pid, "problem_id": problem_id, "split": split}
                    reason = None
                    if code_hash in used_sources:
                        reason = "duplicate_source"
                    else:
                        try:
                            code = code_bytes.decode("utf-8")
                            if not code.strip():
                                raise ValueError("empty")
                            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                                "Problem statement:\n" + task["statement"] + "\n\nProposed Python solution:\n" + code}]
                            size = len(prompt_tokens(tokenizer, messages))
                        except (ValueError, UnicodeDecodeError):
                            reason = "invalid_source_or_prompt"
                        else:
                            reserve = CONFIG["generation"]["max_tokens"] if split == "test" else 1
                            if size + reserve > CONFIG["context"]:
                                reason = "context_overflow"
                    if reason is None and split == "test" and test_per_problem is not None and retained >= test_per_problem:
                        reason = "test_per_problem_cap"
                    if reason is None:
                        available = sorted(names - missing.keys())
                        for name in available:
                            if name not in cache:
                                cache[name] = case_info(folder, name)
                        cases = [cache[n] for n in available]
                        row = {**base, "messages": messages}
                        target, witness = target_row(row, folder, cases, tokenizer, max_bytes)
                        if split != "test" and target is None:
                            reason = "no_mapped_target_within_token_budget" if cases else "all_mapped_cases_missing"
                    if reason:
                        excluded[reason] += 1
                        jsonline(streams["exclusions"], {**base, "source_file": filename, "reason": reason,
                                **({"retained_pair": used_sources[code_hash]} if reason == "duplicate_source" else {})})
                        continue
                    retained += 1
                    used_sources[code_hash] = pid
                    by_split[split] += 1
                    included_problems[split].add(problem_id)
                    provenance = {**base, "source_file": filename, "code_sha256": code_hash, "problem_url": task["url"],
                                  "problem_archive_id": folder.name, "atcoder_slug": slug,
                                  "statement_sha256": task["statement_sha256"], "metainfo_sha256": task["meta_sha256"],
                                  "mapped_cases": [{k: c[k] for k in ("case", "stdin_sha256", "expected_sha256")} for c in cases],
                                  "missing_mapped_cases": sorted(names & missing.keys()),
                                  "target_case": witness["case"] if witness is not None else None}
                    jsonline(streams["provenance"], provenance)
                    if split == "test":
                        jsonline(streams["test_prompts"], row)
                        jsonline(streams["test_pairs"], {**base, "code": code, "code_sha256": code_hash,
                                "atcoder_slug": slug, "problem_url": task["url"], "problem_archive_id": folder.name,
                                "published_witnesses": cases})
                        if target is not None:
                            nll_count += 1
                            jsonline(streams["test_known_targets"], target)
                    else:
                        jsonline(streams[split], target)
        manifest = {"dataset": "TrickyBugs", "release": SOURCE, "source_name": source.name,
                    "archive_sha256": sha256_file(source) if source.is_file() else None,
                    "seed": CONFIG["seed"], "base": {k: CONFIG["base"][k] for k in ("repo", "revision")},
                    "context": CONFIG["context"], "max_new_tokens": CONFIG["generation"]["max_tokens"],
                    "template_sha256": fingerprint(tokenizer.chat_template),
                    "preparation_sha256": sha256_file(Path(__file__)),
                    "tokenization_sha256": sha256_file(Path(__file__).with_name("model_io.py")),
                    "assignment": assignment, "test_per_problem": test_per_problem, "reserved_test_slugs": sorted(reserved),
                    "absent_reserved_slugs": sorted(set(reserved) - set(tasks)),
                    "split_problem_ids": {s: sorted(included_problems[s]) for s in SPLITS},
                    "included": {s: by_split[s] for s in SPLITS}, "source_counts": dict(counts),
                    "excluded": dict(excluded), "test_known_targets": {"included": nll_count, "total": by_split["test"]},
                    "supervision": "published test_program_mapping (author-reported failure); no local re-execution",
                    "ready_for_training": all(by_split[s] for s in SPLITS),
                    "outputs_sha256": {p.name: sha256_file(p) for p in sorted(stage.glob("*.jsonl"))}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="TrickyBugs.zip, problems.tar.gz or extracted tree")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Optional Hugging Face tokenizer cache")
    parser.add_argument("--test-per-problem", type=int, help="Predeclared cap per holdout problem; default all eligible")
    args = parser.parse_args()
    from atcoder_oracles import HOLDOUT_SLUGS
    from transformers import AutoTokenizer

    base = CONFIG["base"]
    tokenizer = AutoTokenizer.from_pretrained(base["repo"], revision=base["revision"], trust_remote_code=False,
                                              cache_dir=args.cache_dir)
    manifest = freeze(args.source, args.out, tokenizer, reserved=HOLDOUT_SLUGS, test_per_problem=args.test_per_problem)
    print(json.dumps({"included": manifest["included"], "test_known_targets": manifest["test_known_targets"],
                      "excluded": manifest["excluded"]}, sort_keys=True))
    if not manifest["ready_for_training"]:
        parser.exit(1, "An empty split remains after filtering; see manifest.json and exclusions.jsonl\n")


if __name__ == "__main__":
    main()
