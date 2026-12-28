"""Recover an interrupted inference checkpoint while holding the prediction lock."""

import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path

from ..io import digest, read, seal, write

_ARTIFACTS = ("inference.json", "inference.json.sha256", "timings.jsonl")
_JOURNAL = ".inference-checkpoint.json"


def checkpoint_pending(destination: Path) -> bool:
    return (destination / _JOURNAL).exists()


def launch_receipt_path(destination: Path, token: str) -> Path:
    if not token or any(character not in "0123456789abcdef" for character in token):
        raise ValueError("Token de lançamento inválido.")
    return destination / ".inference-launches" / f"{token}.receipt"


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"


def _journal_hash(payload) -> str:
    return _hash(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def _artifacts(snapshot) -> dict[str, bytes]:
    evidence = _encode(snapshot)
    timings = "".join(json.dumps(row) + "\n" for row in snapshot["cases"]).encode()
    return dict(
        zip(_ARTIFACTS, (evidence, (_hash(evidence) + "\n").encode(), timings), strict=True)
    )


def _atomic_bytes(path: Path, data: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f"{path.name}.tmp-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recover_checkpoint(destination: Path, *, confirmed_launch_token: str | None = None) -> None:
    """Replay only a verified journal. Unjournaled changes remain errors on resume."""
    journal = destination / _JOURNAL
    for name in (*_ARTIFACTS, _JOURNAL):
        for temporary in destination.glob(f"{name}.tmp-*"):
            temporary.unlink(missing_ok=True)
    receipts = destination / ".inference-launches"
    if receipts.is_dir():
        for temporary in receipts.glob(".launch-*"):
            temporary.unlink(missing_ok=True)
    if not journal.exists():
        return
    if (destination / "prediction-manifest.json").exists():
        raise ValueError("Checkpoint pendente em rodada já publicada.")
    record = read(journal)
    payload = record.get("payload")
    if not isinstance(payload, dict) or record.get("sha256") != _journal_hash(payload):
        raise ValueError("Journal de inferência alterado.")
    snapshot = payload.get("snapshot")
    before = payload.get("before")
    launch_token = payload.get("launch_token")
    if (
        payload.get("version") != 1
        or not isinstance(snapshot, dict)
        or not isinstance(snapshot.get("cases"), list)
        or not isinstance(before, dict)
        or set(before) != set(_ARTIFACTS)
        or any(value is not None and not isinstance(value, str) for value in before.values())
        or (
            launch_token is not None
            and (
                not isinstance(launch_token, str)
                or len(launch_token) != 32
                or any(character not in "0123456789abcdef" for character in launch_token)
            )
        )
        or snapshot.get("plan_sha256") != digest(destination / "plan.json")
        or snapshot.get("system_sha256") != digest(destination / "system.json")
    ):
        raise ValueError("Journal de inferência incompatível com o plano ou sistema.")
    after = _artifacts(snapshot)
    receipt = launch_receipt_path(destination, launch_token) if launch_token else None
    launched = (
        launch_token is None
        or launch_token == confirmed_launch_token
        or (receipt is not None and receipt.is_file())
    )
    if receipt is not None and receipt.exists() and receipt.read_text() != launch_token:
        raise ValueError("Recibo de lançamento incompatível com o journal.")
    for name, expected in after.items():
        path = destination / name
        prior = before[name]
        try:
            prior_data = base64.b64decode(prior, validate=True) if prior is not None else None
        except ValueError as error:
            raise ValueError("Journal de inferência contém conteúdo anterior inválido.") from error
        if not path.exists():
            valid = prior_data is None
        else:
            current = path.read_bytes()
            valid = current == prior_data or current == expected
            # seal() may have been interrupted after truncating its file.
            if name == "inference.json.sha256" and (
                expected.startswith(current)
                or (prior_data is not None and prior_data.startswith(current))
            ):
                valid = True
        if not valid:
            raise ValueError(f"Artefato divergente do journal de inferência: {name}")
    intended = (
        after
        if launched
        else {
            name: base64.b64decode(data, validate=True) if data is not None else None
            for name, data in before.items()
        }
    )
    for name, data in intended.items():
        path = destination / name
        if data is None:
            path.unlink(missing_ok=True)
        else:
            _atomic_bytes(path, data)
    journal.unlink()
    _sync_directory(destination)
    if receipt is not None:
        receipt.unlink(missing_ok=True)
        _sync_directory(receipt.parent)


def resolve_launch_checkpoint(destination: Path, token: str, *, confirmed_launched: bool) -> bool:
    """Resolve a launch using its durable receipt or a completed confirmation."""
    receipt = launch_receipt_path(destination, token)
    launched = receipt.is_file()
    if launched and receipt.read_text() != token:
        raise ValueError("Recibo de lançamento incompatível com o token.")
    journal = destination / _JOURNAL
    if journal.exists():
        record = read(journal)
        payload = record.get("payload", {})
        pending_token = payload.get("launch_token")
        if pending_token not in (token, None):
            raise ValueError("Journal de lançamento pertence a outro token.")
        # A regular checkpoint can replace the launch journal only after the
        # runner has confirmed the receipt and entered its on_started callback.
        if pending_token is None:
            recover_checkpoint(destination)
            return True
        recover_checkpoint(
            destination, confirmed_launch_token=token if confirmed_launched else None
        )
        launched = launched or confirmed_launched
    elif receipt.exists():
        receipt.unlink()
        _sync_directory(receipt.parent)
    # The on_started callback can already have committed the journal and
    # removed the receipt. Never manufacture a receipt from an in-memory flag.
    return launched or confirmed_launched


def checkpoint(
    destination: Path, snapshot, *, seal_file=seal, launch_token: str | None = None
) -> None:
    """Journal the entire next snapshot before replacing any canonical artifact."""
    recover_checkpoint(destination)
    before = {
        name: base64.b64encode((destination / name).read_bytes()).decode()
        if (destination / name).is_file()
        else None
        for name in _ARTIFACTS
    }
    payload = {"version": 1, "before": before, "snapshot": snapshot, "launch_token": launch_token}
    journal = destination / _JOURNAL
    _atomic_bytes(journal, _encode({"payload": payload, "sha256": _journal_hash(payload)}))
    write(destination / "inference.json", snapshot)
    _sync_file_and_directory(destination / "inference.json")
    seal_file(destination / "inference.json")
    _sync_file_and_directory(destination / "inference.json.sha256")
    _atomic_bytes(destination / "timings.jsonl", _artifacts(snapshot)["timings.jsonl"])
    if launch_token is None:
        journal.unlink()
        _sync_directory(destination)


def _sync_directory(path: Path) -> None:
    directory_fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _sync_file_and_directory(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    _sync_directory(path.parent)
