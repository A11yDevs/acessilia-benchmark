"""Validate the fixed DrDocBench-48 window selection against its source snapshot."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ..io import digest, local_path, read
from .catalog import MANIFEST

DATASET = "drdocbench-dev"
POLICY = "drdocbench-48"
INVENTORY_SHA256 = "d2d5e67f0f976a1d1f6149dff57f19bece69668c283ce202bb1e9bf6bff42df7"
SELECTION_SHA256 = "c216dcfe74e30c97d792129ddbe216710c9d57c14270890d6cb9b78ab76bf90b"
CLASSIFICATION_SHA256 = "8f897602f58d16c657dd1c0a669a69bcee1bfc50a2f517736eb311391823bd0b"
WINDOW_COUNT = 48
WINDOW_SIZE = 2
PHASE_COUNTS = {"subject_coverage": 38, "reinforcement": 10}
FILES = {"image": "images", "annotation": "references", "markdown": "reference_markdown"}


def read_inventory(snapshot, spec):
    manifest = read(snapshot / MANIFEST)
    expected = {
        "schema_version": 1,
        "dataset_id": DATASET,
        "revision": spec["revision"],
        "split": "dev",
        "repo_id": spec["repo_id"],
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("O inventário Dr.DocBench não corresponde à revisão do catálogo.")
    files = manifest["files"]
    inventory = {record["path"]: record for record in files}
    if len(files) != spec["expected_files"] or len(inventory) != len(files):
        raise ValueError("Inventário Dr.DocBench incompleto ou com caminhos duplicados.")
    if sum(record["bytes"] for record in files) != spec["expected_bytes"]:
        raise ValueError("O tamanho do inventário Dr.DocBench não corresponde ao catálogo.")
    rows = []
    for name, record in sorted(inventory.items()):
        if not isinstance(record["sha256"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", record["sha256"]
        ):
            raise ValueError(f"SHA-256 inválido no inventário Dr.DocBench: {name}.")
        rows.append([name, record["bytes"], record["sha256"]])
    checksum = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    return inventory, checksum


def _case(snapshot, inventory, row):
    subject, document = row["subject"], row["document_id"]
    if any(
        not value or value in {".", ".."} or "/" in value or "\\" in value
        for value in (subject, document)
    ):
        raise ValueError("Assunto ou documento inválido no DrDocBench-48.")
    pages = row["pages"]
    numbers = [page["page_number"] for page in pages]
    if (
        len(numbers) != WINDOW_SIZE
        or any(type(number) is not int or number < 1 for number in numbers)
        or numbers[1] != numbers[0] + 1
    ):
        raise ValueError("O DrDocBench-48 exige janelas de duas páginas consecutivas.")
    start, end = numbers
    case_id = f"{subject}/{document}_page_{start}-{end}"
    if row["id"] != case_id:
        raise ValueError(f"Identidade da janela DrDocBench-48 diverge: {row['id']}.")
    case = {
        "id": case_id,
        "prediction": case_id + ".md",
        "document_id": document,
        "subject": subject,
        "page_numbers": numbers,
        **{key: [] for key in FILES.values()},
    }
    for page, number in zip(pages, numbers, strict=True):
        if page["id"] != f"{subject}/{document}/page_{number}" or page["blank"] is not False:
            raise ValueError(f"Identidade ou anotação da página diverge: {case_id}.")
        expected_files = {
            "image": f"images/page_{number}.jpg",
            "annotation": f"json/{document}_page_{number}.json",
            "markdown": f"mds/{document}_{number}.md",
        }
        for role, filename in expected_files.items():
            relative = f"dev/{subject}/{document}/{filename}"
            entry = page["files"][role]
            if entry != inventory.get(relative):
                raise ValueError(f"Arquivo do DrDocBench-48 diverge do inventário: {relative}.")
            path = local_path(snapshot, relative)
            if role == "annotation":
                annotations = read(path)
                if not isinstance(annotations, list) or len(annotations) != 1:
                    raise ValueError(
                        f"A página do DrDocBench-48 não tem registro de anotação: {relative}."
                    )
                info = annotations[0]["page_info"]
                if info["page_no"] != number or info["page_attribute"] != page["attributes"]:
                    raise ValueError(
                        f"Atributos da página divergem da anotação original: {relative}."
                    )
            case[FILES[role]].append(str(path))
    phase = row["selection_phase"]
    difficulty = row["difficulty"]["band"]
    status = row["continuity"]["status"]
    if (
        phase not in PHASE_COUNTS
        or difficulty not in {"easy", "medium", "hard"}
        or status
        not in {
            "confirmed",
            "related",
            "reviewed_no_continuation",
            "unverified",
        }
    ):
        raise ValueError(f"Classificação de janela inválida no DrDocBench-48: {case_id}.")
    case["selection_group"] = {
        "phase": phase,
        "difficulty_band": difficulty,
        "continuity_status": status,
        "continuity_type": row["continuity"]["type"],
    }
    return case


def validate_manifest(manifest, snapshot, spec):
    """Return exactly the windows declared by the ordered manifest."""
    try:
        expected = {
            "schema_version": 1,
            "selection_status": "final",
            "selection_policy": POLICY,
            "dataset": DATASET,
            "dataset_revision": spec["revision"],
            "dataset_source": spec["source"],
            "seed": 42,
            "window_size": WINDOW_SIZE,
            "count": WINDOW_COUNT,
            "unique_pages": WINDOW_SIZE * WINDOW_COUNT,
        }
        for field, value in expected.items():
            if manifest.get(field) != value:
                raise ValueError(f"Manifesto DrDocBench-48 incompatível: {field}.")
        inventory, checksum = read_inventory(snapshot, spec)
        if checksum != INVENTORY_SHA256:
            raise ValueError("O inventário diverge da revisão canônica do DrDocBench-48.")
        if manifest["snapshot_inventory_sha256"] != checksum:
            raise ValueError("O hash do inventário do DrDocBench-48 diverge do snapshot.")
        rows = manifest["windows"]
        ids = [row["id"] for row in rows]
        if len(set(ids)) != WINDOW_COUNT or len(ids) != WINDOW_COUNT or manifest["case_ids"] != ids:
            raise ValueError("IDs ou ordem das janelas divergem no manifesto DrDocBench-48.")
        actual_ids = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if actual_ids != SELECTION_SHA256 or manifest["selection_sha256"] != SELECTION_SHA256:
            raise ValueError("O hash dos IDs ordenados do DrDocBench-48 diverge.")
        labels = [
            [
                row["selection_phase"],
                row["difficulty"]["band"],
                row["continuity"]["status"],
                row["continuity"]["type"],
            ]
            for row in rows
        ]
        encoded = json.dumps(labels, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != CLASSIFICATION_SHA256:
            raise ValueError("Classificação divergente da política DrDocBench-48.")
        cases = [_case(snapshot, inventory, row) for row in rows]
        pages = [page for row in rows for page in row["pages"]]
        if len({page["id"] for page in pages}) != len(pages) or len(
            {page["files"]["image"]["sha256"] for page in pages}
        ) != len(pages):
            raise ValueError("O manifesto DrDocBench-48 contém páginas ou imagens repetidas.")
        if Counter(row["selection_phase"] for row in rows) != PHASE_COUNTS:
            raise ValueError("A composição por fase diverge no DrDocBench-48.")
        covered = {row["subject"] for row in rows if row["selection_phase"] == "subject_coverage"}
        if (
            len(covered) != PHASE_COUNTS["subject_coverage"]
            or {row["subject"] for row in rows} != covered
        ):
            raise ValueError("A cobertura por assunto diverge no DrDocBench-48.")
        return cases
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Estrutura inválida no manifesto ou inventário DrDocBench-48.") from error


def manifest_identity(manifest, path: Path):
    return {
        "policy": manifest["selection_policy"],
        "manifest": path.name,
        "manifest_sha256": digest(path),
        "selection_sha256": manifest["selection_sha256"],
        "snapshot_inventory_sha256": manifest["snapshot_inventory_sha256"],
        "seed": manifest["seed"],
        "window_size": manifest["window_size"],
        "count": manifest["count"],
    }


def plan_hashes(manifest, snapshot):
    inputs, references = {}, {}
    for row in manifest["windows"]:
        for page in row["pages"]:
            for role in FILES:
                file = page["files"][role]
                target = inputs if role == "image" else references
                target[str(snapshot / file["path"])] = file["sha256"]
    return {"input_sha256": inputs, "reference_sha256": references}
