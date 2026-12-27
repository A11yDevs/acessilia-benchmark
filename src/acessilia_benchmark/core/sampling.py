"""Deterministic stratified page and window selection."""

import hashlib
from collections import defaultdict, deque
from pathlib import Path

from ..io import read
from . import olmocr
from .catalog import load_registry
from .workspace import Workspace


def ordered_cases(workspace: Workspace, dataset, data_dir, seed, window_size=2):
    """Stable stratification by source, subject or Ai2's PDF category."""
    if window_size not in (1, 2):
        raise ValueError("Janela deve ter uma ou duas páginas.")
    spec = load_registry(workspace)[dataset]
    snapshot = data_dir / dataset / spec["revision"]
    groups = defaultdict(list)
    if dataset == "omnidocbench":
        for page in read(snapshot / "OmniDocBench.json"):
            info = page["page_info"]
            image = snapshot / "images" / Path(info["image_path"]).name
            case = {
                "id": image.stem,
                "images": [str(image)],
                "prediction": image.stem + ".md",
                "reference_pages": [page],
            }
            group = str(info.get("page_attribute", {}).get("data_source", "unknown"))
            groups[group].append(case)
    elif dataset == olmocr.DATASET:
        for group, case in olmocr.pdf_cases(snapshot, spec):
            groups[group].append(case)
    else:
        for folder in sorted((snapshot / spec["split"]).glob("*/*")):
            if not folder.is_dir():
                continue
            subject, doc = (folder.parent.name, folder.name)
            pages = sorted(
                folder.glob("images/page_*.jpg"), key=lambda path: int(path.stem.split("_")[-1])
            )
            windows = (
                [(p,) for p in pages]
                if window_size == 1
                else list(zip(pages, pages[1:], strict=False))
            )
            for window in windows:
                numbers = [int(p.stem.split("_")[-1]) for p in window]
                start, end = numbers[0], numbers[-1]
                if window_size == 2 and end != start + 1:
                    continue
                refs = [folder / "json" / f"{doc}_page_{n}.json" for n in numbers]
                if spec["evaluator"] is not None and not any(read(ref) for ref in refs):
                    continue
                name = f"{doc}_page_{start}-{end}"
                groups[subject].append(
                    {
                        "id": f"{subject}/{name}",
                        "images": [str(p) for p in window],
                        "document_id": doc,
                        "subject": subject,
                        "page_numbers": numbers,
                        "prediction": f"{subject}/{name}.md",
                        "references": [str(ref) for ref in refs] if spec["evaluator"] else [],
                        "reference_markdown": [
                            str(folder / "mds" / f"{doc}_{n}.md")
                            for n in numbers
                            if spec["evaluator"] is not None
                        ],
                    }
                )
    queues = []
    for group in sorted(
        groups, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()
    ):
        entries = sorted(
            groups[group],
            key=lambda case: hashlib.sha256(f"{seed}:{case['id']}".encode()).hexdigest(),
        )
        queues.append(deque(entries))
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.popleft()
