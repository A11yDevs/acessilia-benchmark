import json

import pytest

from acessilia_benchmark.core.olmocr import pdf_cases
from acessilia_benchmark.io import write


def test_rejects_annotation_without_a_pdf_in_the_snapshot(tmp_path):
    reference = "bench_data/tables.jsonl"
    write(tmp_path / "download-manifest.json", {"files": [{"path": reference}]})
    path = tmp_path / reference
    path.parent.mkdir()
    path.write_text(json.dumps({"id": "one", "page": 1, "pdf": "missing.pdf"}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing\.pdf"):
        list(pdf_cases(tmp_path))
