import hashlib
import json

import pytest

from acessilia_benchmark.io import digest, write


@pytest.fixture
def pin_olmocr_inventory():
    def pin(snapshot, **identity):
        files = [
            {
                "path": path.relative_to(snapshot).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in sorted((snapshot / "bench_data").rglob("*"))
            if path.is_file()
        ]
        write(
            snapshot / "download-manifest.json",
            dict(identity, schema_version=1, dataset_id="olmocr-bench", files=files),
        )
        rows = sorted([f["path"], f["bytes"], f["sha256"]] for f in files)
        checksum = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        return dict(
            identity,
            expected_files=len(files),
            expected_bytes=sum(f["bytes"] for f in files),
            inventory_sha256=checksum,
        )

    return pin
