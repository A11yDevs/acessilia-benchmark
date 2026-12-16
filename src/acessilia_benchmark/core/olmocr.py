"""The single-page inputs and assertion references shipped with olmOCR-Bench."""

import json
from collections import defaultdict
from pathlib import PurePosixPath

from ..io import local_path, read
from .catalog import MANIFEST

DATASET = "olmocr-bench"
REQUIREMENTS = "evaluation/olmocr-requirements.txt"
CANDIDATE = "acessilia"


def read_tests(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def pdf_cases(snapshot):
    bench = snapshot / "bench_data"
    pdfs = bench / "pdfs"
    inventory = [PurePosixPath(row["path"]) for row in read(snapshot / MANIFEST)["files"]]
    references = defaultdict(list)
    test_ids = set()
    for filename in sorted(inventory):
        if filename.parent != PurePosixPath("bench_data") or filename.suffix != ".jsonl":
            continue
        path = local_path(snapshot, filename.as_posix())
        for row in read_tests(path):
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
