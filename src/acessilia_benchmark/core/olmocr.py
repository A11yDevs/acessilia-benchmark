"""The single-page inputs and assertion references shipped with olmOCR-Bench."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

from ..io import local_path, read
from .catalog import MANIFEST, check_inventory
from .stratification import stratified_cases

DATASET = "olmocr-bench"
REQUIREMENTS = "evaluation/olmocr-requirements.txt"
CANDIDATE = "acessilia"


def read_tests(path, *, expected_sha256=None):
    if expected_sha256 is None:
        stream = path.open(encoding="utf-8")
    else:
        # Parse the exact bytes checked against the plan, without reopening the file.
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"Anotações Ai2 divergentes do plano: {path.name}")
        stream = io.StringIO(content.decode("utf-8"), newline=None)
    with stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _inventory(snapshot, spec):
    files = read(snapshot / MANIFEST)["files"]
    check_inventory(DATASET, spec, files)
    return {PurePosixPath(row["path"]): row["sha256"] for row in files}


def validate_seed(seed):
    if type(seed) is not int:
        raise ValueError("Seleção olmOCR com semente inválida.")


def normalize_limit(limit):
    if limit is None:
        return 0
    if type(limit) is not int or limit < 0:
        raise ValueError("Seleção olmOCR com limite inválido.")
    return limit


def verify_plan_inventory(plan, spec):
    """Check both file authenticity and coverage, including legacy sealed plans."""
    snapshot = Path(plan["snapshot"])
    inventory = _inventory(snapshot, spec)
    for key in ("input_sha256", "reference_sha256"):
        for path, checksum in plan[key].items():
            relative = PurePosixPath(Path(path).relative_to(snapshot).as_posix())
            if inventory.get(relative) != checksum:
                raise ValueError("Arquivo do plano divergente do inventário canônico olmOCR.")

    seed = plan.get("seed")
    validate_seed(seed)
    limit = plan["limit"]
    groups = defaultdict(list)
    for group, case in _pdf_cases(snapshot, inventory):
        groups[group].append(case)
    selected = list(stratified_cases(groups, seed))[: limit or None]
    if [c["id"] for c in plan["cases"]] != [c["id"] for c in selected]:
        raise ValueError("Seleção de PDFs olmOCR divergente. Prepare uma nova rodada.")

    inputs, references = set(), set()
    for case, expected in zip(plan["cases"], selected, strict=True):
        if case["images"] != expected["images"] or case.get("references") != expected["references"]:
            raise ValueError(
                f"Cobertura olmOCR divergente para {case['id']}. Prepare uma nova rodada."
            )
        inputs.update(expected["images"])
        references.update(expected["references"])
    if inputs != plan["input_sha256"].keys() or references != plan["reference_sha256"].keys():
        raise ValueError("Cobertura de arquivos olmOCR divergente. Prepare uma nova rodada.")


def pdf_cases(snapshot, spec):
    yield from _pdf_cases(snapshot, _inventory(snapshot, spec))


def _pdf_cases(snapshot, inventory):
    pdfs = snapshot / "bench_data/pdfs"
    references = defaultdict(list)
    test_ids = set()
    for filename in sorted(inventory):
        if filename.parent != PurePosixPath("bench_data") or filename.suffix != ".jsonl":
            continue
        path = local_path(snapshot, filename.as_posix())
        for row in read_tests(path, expected_sha256=inventory[filename]):
            if row["page"] != 1 or row["id"] in test_ids:
                raise ValueError(f"Teste olmOCR-Bench duplicado ou fora da página 1: {row['id']}")
            test_ids.add(row["id"])
            if str(path) not in references[row["pdf"]]:
                references[row["pdf"]].append(str(path))

    pdf_prefix = PurePosixPath("bench_data/pdfs")
    paths = {
        path.relative_to(pdf_prefix).as_posix(): local_path(snapshot, path.as_posix())
        for path in inventory
        if path.is_relative_to(pdf_prefix) and path.suffix == ".pdf"
    }
    missing = references.keys() - paths.keys()
    if missing or not references:
        raise ValueError(f"Referências olmOCR-Bench incompletas ou sem PDF: {sorted(missing)[:3]}")
    for filename, path in sorted(paths.items()):
        stem = path.relative_to(pdfs).with_suffix("").as_posix()
        yield (
            path.parent.relative_to(pdfs).as_posix(),
            {
                "id": stem,
                "images": [str(path)],
                "prediction": f"{stem}_pg1_repeat1.md",
                "references": references.get(filename, []),
            },
        )
