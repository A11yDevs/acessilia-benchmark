"""Create immutable evaluation plans and validate artifacts."""

import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ..io import digest, local_path, read, seal, verify_seal, write
from . import dr_selection, olmocr
from .catalog import load_registry, verify
from .sampling import ordered_cases
from .selection import (
    SELECTION_FILENAME,
    manifest_identity,
    parse_selection_manifest,
    selection_cases,
    validate_run_selection,
    validate_selection_options,
)
from .workspace import Workspace

ISOLATED_CORE_CACHE = (
    "per-invocation temporary Core cache; external provider caches follow server configuration"
)


def environment_lock(workspace, dataset):
    return workspace.root / (
        olmocr.REQUIREMENTS if dataset == olmocr.DATASET else "evaluation/uv.lock"
    )


def single_page(dataset):
    return dataset in {"omnidocbench", olmocr.DATASET}


def prepare(
    workspace: Workspace,
    dataset,
    name,
    data_dir,
    limit,
    seed,
    fixture=False,
    window_size=2,
    selection_file=None,
    runtime_only=False,
):
    destination = workspace.run_dir(name)
    if destination.exists():
        raise ValueError("Rodada já existe; escolha outro nome para preservar os resultados.")
    if dataset == olmocr.DATASET:
        olmocr.validate_seed(seed)
        limit = olmocr.normalize_limit(limit)
    if selection_file:
        validate_selection_options(dataset, limit, seed, window_size, fixture=fixture)
    spec = load_registry(workspace)[dataset]
    snapshot = data_dir / dataset / spec["revision"]
    if fixture and spec["evaluator"] is None:
        raise ValueError("Dataset sem referências; smoke indisponível. Use prepare e predict.")
    verify(dataset, spec, data_dir)
    selection = None
    dr_fixed = selection_file and dataset == dr_selection.DATASET
    cases = [] if dr_fixed else list(ordered_cases(workspace, dataset, data_dir, seed, window_size))
    if selection_file:
        selection_bytes = Path(selection_file).expanduser().read_bytes()
        selection_manifest = parse_selection_manifest(selection_bytes)
        cases = selection_cases(selection_manifest, dataset, snapshot, spec, cases)
    if fixture and dataset != olmocr.DATASET:

        def categories(case):
            pages = case.get("reference_pages")
            if pages is None:
                pages = [page for path in case["references"] for page in read(Path(path))]
            return {block["category_type"] for page in pages for block in page["layout_dets"]}

        chosen = {}
        for category in ("equation_isolated", "table", "text_block"):
            match = next((case for case in cases if category in categories(case)), None)
            if match is None:
                raise ValueError(f"Autoverificação não encontrou {category} no dataset.")
            chosen[match["id"]] = match
        for case in cases:
            if len(chosen) >= limit:
                break
            chosen[case["id"]] = case
        cases = list(chosen.values())
    elif limit:
        cases = cases[:limit]
    if not cases:
        raise ValueError("Amostra vazia.")
    predictions = [case["prediction"] for case in cases]
    if len(predictions) != len(set(predictions)):
        raise ValueError("Colisão de nomes de previsões.")
    lock = environment_lock(workspace, dataset)
    lock_hash = None if runtime_only and not lock.is_file() else digest(lock)
    destination.mkdir(parents=True)
    if selection_file:
        selection_path = destination / SELECTION_FILENAME
        selection_path.write_bytes(selection_bytes)
        identity = dr_selection.manifest_identity if dr_fixed else manifest_identity
        selection = identity(selection_manifest, selection_path)
    if dataset == "omnidocbench":
        pages = []
        for reference_index, case in enumerate(cases):
            case["reference_index"] = reference_index
            pages.append(case.pop("reference_pages")[0])
        write(destination / "ground-truth.json", pages)
        references = [str(destination / "ground-truth.json")]
    else:
        references = sorted({path for case in cases for path in case["references"]})
    inputs = sorted({image for case in cases for image in case["images"]})
    hashes = (
        dr_selection.plan_hashes(selection_manifest, snapshot)
        if dr_fixed
        else {
            "input_sha256": {path: digest(Path(path)) for path in inputs},
            "reference_sha256": {path: digest(Path(path)) for path in references},
        }
    )
    plan = {
        "schema_version": 2,
        "dataset": dataset,
        "dataset_revision": spec["revision"],
        "snapshot": str(snapshot),
        "seed": seed,
        "window_size": 1 if single_page(dataset) else window_size,
        "limit": limit,
        "fixture": fixture,
        "cases": cases,
        "selection": selection,
        "unique_pages": len(inputs),
        "windows": len(cases),
        "evaluator": spec["evaluator"],
        "environment_lock_sha256": lock_hash,
        "created_at": datetime.now(UTC).isoformat(),
        **hashes,
    }
    write(destination / "plan.json", plan)
    seal(destination / "plan.json")
    for case in cases:
        write(
            local_path(destination / "requests", case["prediction"] + ".json"),
            {"id": case["id"], "images": case["images"]},
        )
    print(f"Rodada {name}: {len(cases)} casos, {len(inputs)} páginas únicas → {destination}")
    return (destination, plan)


def run_reference_hashes(destination, plan):
    references = plan.get("reference_sha256", {})
    if plan.get("dataset") == "omnidocbench" and references:
        if len(references) != 1:
            raise ValueError("O plano OmniDocBench deve selar uma única referência de avaliação.")
        # Copied runs can retain the original absolute path in their sealed plan.
        return {str(destination / "ground-truth.json"): next(iter(references.values()))}
    return references


def load_plan(workspace: Workspace, name, *, check_lock=True):
    destination = workspace.run_dir(name)
    plan = read(destination / "plan.json")
    if plan.get("schema_version") != 2:
        raise ValueError(
            "Rodada antiga; preserve os relatórios e prepare uma nova rodada (schema 2)."
        )
    verify_seal(destination / "plan.json")
    if not isinstance(plan.get("fixture"), bool) or not plan.get("cases"):
        raise ValueError("Plano inválido: fixture/casos.")
    spec = load_registry(workspace)[plan["dataset"]]
    validate_run_selection(destination, plan, spec)
    if plan["dataset"] == olmocr.DATASET:
        if "limit" not in plan:
            raise ValueError("Seleção olmOCR sem limite declarado.")
        # Preserve the sealed legacy file while exposing the same limit as new plans.
        plan["limit"] = olmocr.normalize_limit(plan["limit"])
        olmocr.verify_plan_inventory(plan, spec)
    if len({case["id"] for case in plan["cases"]}) != len(plan["cases"]):
        raise ValueError("IDs de casos duplicados.")
    for case in plan["cases"]:
        local_path(destination / "predictions", case["prediction"])
    if plan["evaluator"] != spec["evaluator"]:
        raise ValueError("A configuração do avaliador mudou desde a preparação.")
    lock_hash = plan["environment_lock_sha256"]
    if (
        check_lock
        and plan["evaluator"] is not None
        and lock_hash is not None
        and lock_hash != digest(environment_lock(workspace, plan["dataset"]))
    ):
        raise ValueError("O lock Python mudou desde a preparação.")
    references = run_reference_hashes(destination, plan)
    if plan["dataset"] == "omnidocbench" and not references:
        raise ValueError("Referência OmniDocBench ausente do plano.")
    for hashes in (plan["input_sha256"], references):
        for path, expected in hashes.items():
            if not Path(path).is_file() or digest(Path(path)) != expected:
                raise ValueError(f"Entrada/referência alterada: {path}")
    return (destination, plan)


def prediction_hashes(folder, plan):
    expected = {case["prediction"] for case in plan["cases"]}
    actual = {path.relative_to(folder).as_posix() for path in folder.rglob("*.md")}
    missing, extra = (expected - actual, actual - expected)
    if missing or extra:
        raise ValueError(
            f"Cobertura inválida: {len(missing)} ausentes, {len(extra)} extras; exemplos: {sorted(missing)[:3]} / {sorted(extra)[:3]}"
        )
    return {name: digest(local_path(folder, name)) for name in sorted(expected)}


def _metadata_hashes(folder):
    return {
        path.relative_to(folder).as_posix(): digest(path)
        for path in folder.rglob("*.metadata.json")
    }


def bound_manifest(destination, binding):
    raw = (destination / "prediction-manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding["prediction_manifest_sha256"]:
        raise ValueError("Manifesto de previsões alterado durante a avaliação.")
    return json.loads(raw)


def inference_system(destination, expected_sha256):
    """Parse only the system bytes recorded by the inference checkpoint."""
    raw = (destination / "system.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Sistema alterado após inferência.")
    return json.loads(raw)


def inference_evidence(destination, manifest):
    """Read the exact bytes bound to the manifest and check the ordered timing rows."""
    path = destination / "inference.json"
    verify_seal(path)
    hashes = manifest.get("evidence", {})
    raw = path.read_bytes()
    if hashes.get("inference.json") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Evidência de inferência divergente do manifesto.")
    evidence = json.loads(raw)
    timings = destination / "timings.jsonl"
    if not timings.is_file():
        raise ValueError("Evidência divergente: timings.jsonl ausente.")
    raw = timings.read_bytes()
    if hashes.get("timings.jsonl") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Hash de timings.jsonl divergente do manifesto.")
    if [json.loads(line) for line in raw.splitlines()] != evidence["cases"]:
        raise ValueError("timings.jsonl divergente de inference.json.")
    return evidence


def _check_inference(destination, plan, manifest, folder):
    """Match each published file to the checkpoint recorded when its case finished."""
    evidence = inference_evidence(destination, manifest)
    if evidence.get("plan_sha256") != manifest["plan_sha256"]:
        raise ValueError("Inferência pertence a outro plano.")
    if evidence.get("system_sha256") != digest(destination / "system.json"):
        raise ValueError("Sistema da inferência alterado.")
    rows = {row["id"]: row for row in evidence["cases"]}
    if (
        evidence["status"] != "ok"
        or len(rows) != len(evidence["cases"])
        or set(rows) != {case["id"] for case in plan["cases"]}
    ):
        raise ValueError("Inferência incompleta ou duplicada.")
    expected_metadata = {}
    for case in plan["cases"]:
        row = rows[case["id"]]
        if row["status"] != "ok":
            raise ValueError("Inferência contém falhas.")
        name = case["prediction"]
        if not row.get("prediction_sha256") or row["prediction_sha256"] != manifest["files"].get(
            name
        ):
            raise ValueError(f"Previsão divergente da inferência: {case['id']}")
        if row.get("metadata_sha256") is not None:
            expected_metadata[Path(name).with_suffix(".metadata.json").as_posix()] = row[
                "metadata_sha256"
            ]
    if (
        manifest.get("metadata", {}) != expected_metadata
        or _metadata_hashes(folder) != expected_metadata
    ):
        raise ValueError("Metadados divergentes da inferência.")


def freeze_predictions(destination, plan, origin, *, expected_hashes=None):
    hashes = prediction_hashes(destination / "predictions", plan)
    evidence = {
        name: digest(destination / name)
        for name in ("system.json", "inference.json", "timings.jsonl")
        if (destination / name).is_file()
    }
    metadata = _metadata_hashes(destination / "predictions")
    if expected_hashes is not None and (hashes != expected_hashes or metadata):
        raise ValueError("Previsões alteradas durante a publicação da importação.")
    manifest = {
        "schema_version": 1,
        "plan_sha256": digest(destination / "plan.json"),
        "origin": origin,
        "files": hashes,
        "evidence": evidence,
        "metadata": metadata,
    }
    if origin["kind"] == "acessilia":
        _check_inference(destination, plan, manifest, destination / "predictions")
    write(destination / "prediction-manifest.json", manifest)
    seal(destination / "prediction-manifest.json")


def validate_predictions(destination, plan):
    path = destination / "prediction-manifest.json"
    verify_seal(path)
    manifest = read(path)
    if manifest.get("plan_sha256") != digest(destination / "plan.json"):
        raise ValueError("Previsões pertencem a outro plano.")
    hashes = prediction_hashes(destination / "predictions", plan)
    if hashes != manifest["files"]:
        raise ValueError("Previsões alteradas após inferência/importação.")
    origin = manifest.get("origin", {}).get("kind")
    expected_origin = "selfcheck" if plan["fixture"] else ("acessilia", "imported")
    if origin not in ((expected_origin,) if isinstance(expected_origin, str) else expected_origin):
        raise ValueError("Origem das previsões incompatível com a rodada.")
    for name, expected in manifest.get("evidence", {}).items():
        if digest(local_path(destination, name)) != expected:
            raise ValueError(f"Evidência de inferência alterada: {name}")
    if origin == "acessilia":
        _check_inference(destination, plan, manifest, destination / "predictions")
    elif manifest.get("metadata", {}) != _metadata_hashes(destination / "predictions"):
        raise ValueError("Metadados de inferência alterados.")
    return hashes


def evaluation_binding(destination, plan, profile, *, source_hashes=None):
    """Bind a quality report to the exact frozen inputs that produced it."""
    manifest_path = destination / "prediction-manifest.json"
    verify_seal(manifest_path)
    manifest = read(manifest_path)
    if source_hashes is None:
        source_root = Path(__file__).resolve().parents[1]
        source_hashes = {
            path.relative_to(source_root).as_posix(): digest(path)
            for path in sorted(source_root.rglob("*.py"))
        }
    return {
        "schema_version": 1,
        "plan_sha256": digest(destination / "plan.json"),
        "prediction_manifest_sha256": digest(manifest_path),
        "dataset": plan["dataset"],
        "dataset_revision": plan["dataset_revision"],
        "selection": plan.get("selection"),
        "unit": "page" if single_page(plan["dataset"]) else "window",
        "window_size": plan["window_size"],
        "case_ids": sorted(case["id"] for case in plan["cases"]),
        "reference_sha256": sorted(plan["reference_sha256"].values()),
        "evaluator": plan["evaluator"],
        "benchmark_source_sha256": source_hashes,
        "profile": profile,
        "environment_lock_sha256": plan["environment_lock_sha256"],
        "prediction_origin": manifest["origin"],
    }


def _check_cache(system):
    if system.get("engine") == "structure":
        return
    if system.get("engine") != "pipeline" or system.get("cache") != ISOLATED_CORE_CACHE:
        raise ValueError(
            "Rodada sem garantia de isolamento do cache do Core. "
            "Execute uma nova inferência e avaliação em outra rodada."
        )


def dataset_identity(plan):
    payload = json.dumps(dataset_signature(plan), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _provenance(destination, manifest, plan):
    origin = manifest["origin"]
    kind = origin["kind"]
    if kind == "imported":
        provenance = origin.get("provenance") or {}
        parents = provenance.get("manifests")
        if (
            provenance.get("source") not in ("external", "acessilia")
            or not isinstance(parents, list)
            or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in parents)
            or (provenance["source"] == "acessilia" and not parents)
        ):
            raise ValueError(
                "Importação sem proveniência verificável. Volte à origem ou execute uma nova inferência."
            )
        if provenance["source"] == "acessilia":
            _check_cache(provenance)
        # Only an original external import has no earlier plan to verify.
        if parents and provenance.get("dataset_sha256") != dataset_identity(plan):
            raise ValueError(
                "Importação sem proveniência verificável do dataset. "
                "Reimporte diretamente da rodada original."
            )
        return provenance
    if kind != "acessilia":
        raise ValueError("Origem inválida para migração. Para autoverificação execute smoke.")
    system_path = destination / "system.json"
    if not system_path.is_file() or manifest.get("evidence", {}).get("system.json") != digest(
        system_path
    ):
        raise ValueError("Sistema da inferência ausente ou alterado. Execute uma nova inferência.")
    system = read(system_path)
    _check_cache(system)
    return {
        "source": "acessilia",
        "engine": system["engine"],
        "cache": system.get("cache"),
        "commit": system.get("commit"),
        "manifests": [],
    }


def require_isolated_core_cache(destination):
    """Check sealed origin evidence even after successive imports."""
    path = destination / "prediction-manifest.json"
    verify_seal(path)
    manifest = read(path)
    if manifest["origin"]["kind"] != "selfcheck":
        _provenance(destination, manifest, read(destination / "plan.json"))


def dataset_signature(plan):
    # Paths and run timestamps differ; content and exact case grouping must agree.
    reference_hashes = plan["reference_sha256"]

    def case_references(case, index):
        return (
            case.get("reference_index", index if plan["dataset"] == "omnidocbench" else None),
            tuple(
                reference_hashes.get(str(path), f"missing:{path}")
                for path in case.get("references", [])
            ),
        )

    return {
        "dataset": plan["dataset"],
        "revision": plan["dataset_revision"],
        "fixture": plan["fixture"],
        "unit": "page" if single_page(plan["dataset"]) else "window",
        "window_size": plan["window_size"],
        "selection": plan.get("selection"),
        "cases": sorted(
            (
                case["id"],
                case["prediction"],
                tuple(plan["input_sha256"][p] for p in case["images"]),
                case.get("document_id"),
                (case.get("selection_group") or {}).get("category"),
                case_references(case, index),
            )
            for index, case in enumerate(plan["cases"])
        ),
        "references": sorted(reference_hashes.values()),
    }


def _migration_plan(run, manifest, destination_plan):
    path = run / "plan.json"
    if not path.is_file():
        raise ValueError("Plano original ausente. Preserve a rodada de origem completa.")
    verify_seal(path)
    if manifest.get("plan_sha256") != digest(path):
        raise ValueError("Manifesto de previsões não pertence ao plano original.")
    original = read(path)
    if original.get("schema_version") != destination_plan["schema_version"]:
        raise ValueError("Versão incompatível do plano original.")
    if dataset_signature(original) != dataset_signature(destination_plan):
        raise ValueError(
            "Planos incompatíveis: dataset, revisão, casos, entradas ou referências diferem."
        )
    return original


@contextmanager
def prediction_lock(destination):
    # Keep the same lock file used by existing predict processes.
    with (destination / ".inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Outra inferência ou importação está usando esta rodada.") from error
        # The inference child may inherit this same open file description.
        # Closing the parent copy then keeps the lock held until the child exits.
        yield lock.fileno()


def import_predictions(workspace, name, source, label):
    destination, plan = load_plan(workspace, name)
    with prediction_lock(destination):
        _import_predictions(destination, plan, source, label)


def _import_predictions(destination, plan, source, label):
    if (destination / ".inference-checkpoint.json").exists():
        raise ValueError(
            "Checkpoint de inferência pendente. Execute --resume antes de importar previsões."
        )
    if any(
        (destination / marker).exists()
        for marker in (
            "system.json",
            "inference.json",
            "inference.json.sha256",
            "timings.jsonl",
            "attempts",
            ".inference-launches",
        )
    ):
        raise ValueError(
            "Inferência já inicializada. Execute --resume antes de importar previsões."
        )
    if plan["fixture"]:
        raise ValueError("Não importe previsões em uma autoverificação.")
    source_manifest = None
    provenance = {"source": "external", "manifests": []}
    # A symlink can move predictions outside the run or point into another run.
    # Inspect both parents, including renamed folders beside a sealed manifest.
    parents = {source.absolute().parent.resolve(), source.resolve().parent}
    for run in sorted(parents):
        manifest = run / "prediction-manifest.json"
        if manifest.is_file():
            verify_seal(manifest)
            candidate = read(manifest)
            if source_manifest is not None and source_manifest != candidate:
                raise ValueError("Manifestos de origem conflitantes no caminho de importação.")
            source_manifest = candidate
            original = _migration_plan(run, candidate, plan)
            provenance = _provenance(run, candidate, original)
            if candidate["origin"]["kind"] == "acessilia":
                _check_inference(run, original, candidate, source)
            # Derive the identity once from the sealed root plan, then carry it unchanged.
            if not provenance["manifests"]:
                provenance = {**provenance, "dataset_sha256": dataset_identity(original)}
            provenance = {**provenance, "manifests": [*provenance["manifests"], digest(manifest)]}
        elif any(
            (run / marker).exists()
            for marker in (
                "plan.json",
                "inference.json",
                "system.json",
                "timings.jsonl",
                "prediction-manifest.json.sha256",
            )
        ):
            raise ValueError(
                "Rodada sem prediction-manifest.json. Restaure o manifesto original "
                "ou execute uma nova inferência."
            )
    hashes = prediction_hashes(source, plan)
    if source_manifest is not None and hashes != source_manifest["files"]:
        raise ValueError("Previsões divergentes do manifesto original. Verifique a origem.")
    output = destination / "predictions"
    if output.exists():
        raise ValueError("Previsões já existem; prepare outra rodada.")
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        stage = Path(temporary) / "predictions"
        for name, expected in hashes.items():
            target = local_path(stage, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_path(source, name), target)
            if digest(target) != expected:
                raise ValueError("Previsão alterada durante a importação.")
            try:
                with target.open(encoding="utf-8") as stream:
                    while stream.read(65536):
                        pass
            except UnicodeDecodeError as error:
                raise ValueError(f"Previsão com UTF-8 inválido: {name}") from error
        stage.rename(output)
    freeze_predictions(
        destination,
        plan,
        {"kind": "imported", "label": label, "provenance": provenance},
        expected_hashes=hashes,
    )
