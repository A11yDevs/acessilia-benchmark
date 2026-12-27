"""Pinned evaluator checkout and Python runtime management."""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess

from ..core.catalog import load_registry
from ..core.olmocr import DATASET as OLMOCR_DATASET
from ..core.olmocr import REQUIREMENTS as OLMOCR_REQUIREMENTS
from ..core.workspace import Workspace
from ..io import digest, local_path, read
from ..processes import git
from .render_tools import environment as render_environment
from .render_tools import required_artifacts

EVALUATION_PYTHON_VERSION = "3.11.17"


def evaluator(workspace: Workspace, dataset):
    spec = load_registry(workspace)[dataset]["evaluator"]
    if spec is None:
        raise ValueError("Dataset sem referências; use evaluate --profile runtime.")
    repo = workspace.root / "vendor" / spec["directory"]
    if not (repo / ".git").exists() or git(repo, "rev-parse", "HEAD") != spec["commit"]:
        raise ValueError("Avaliador ausente ou revisão diferente; execute setup.")
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Avaliador com alterações locais: {repo}")
    return (repo, spec)


def uv_environment(workspace: Workspace):
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(workspace.root / "data/.cache/uv"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(workspace.root / "data/.python"))
    return env


def olmocr_python(workspace):
    return workspace.root / "vendor/olmocr-env/bin/python"


def export_olmocr(repo, commit, target):
    """Read raw Git blobs without checkout filters or archive attributes."""
    git_command = ["git", "--no-replace-objects", "-C", str(repo)]
    tree = subprocess.check_output([*git_command, "ls-tree", "-rz", commit, "--", "olmocr"])
    blobs = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if mode not in (b"100644", b"100755") or kind != b"blob" or not name.startswith(b"olmocr/"):
            raise ValueError(f"Entrada inesperada no avaliador Ai2: {name!r}")
        blobs.append((oid, local_path(target, name.decode())))
    if not blobs:
        raise ValueError("Pacote olmocr ausente na revisão fixada.")
    data = io.BytesIO(
        subprocess.check_output(
            [*git_command, "cat-file", "--batch"], input=b"".join(oid + b"\n" for oid, _ in blobs)
        )
    )
    for oid, path in blobs:
        actual, kind, size = data.readline().split()
        content = data.read(int(size))
        # The pinned repository uses Git's SHA-1 object format.
        object_id = hashlib.sha1(b"blob " + size + b"\0" + content, usedforsecurity=False)
        if (
            actual != oid
            or kind != b"blob"
            or len(content) != int(size)
            or data.read(1) != b"\n"
            or object_id.hexdigest().encode() != oid
        ):
            raise ValueError(f"Blob divergente na exportação Ai2: {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)


def olmocr_environment(workspace):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env | {
        "PYTHONSAFEPATH": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PLAYWRIGHT_BROWSERS_PATH": str(workspace.root / "vendor/olmocr-browsers"),
    }


def check_olmocr_python(workspace, env):
    python = olmocr_python(workspace)
    if not python.is_file():
        raise ValueError("Ambiente Ai2 ausente; execute setup olmocr-bench.")
    version = subprocess.check_output([str(python), "--version"], text=True, env=env).strip()
    if version != f"Python {EVALUATION_PYTHON_VERSION}":
        raise ValueError(
            f"Ambiente Ai2 com {version}, esperado Python {EVALUATION_PYTHON_VERSION}. "
            "Mova vendor/olmocr-env para outro local e execute setup olmocr-bench para recriá-lo."
        )
    return version


def check_olmocr_installation(workspace, env):
    version = check_olmocr_python(workspace, env)
    python = olmocr_python(workspace)
    probe = """from playwright.sync_api import sync_playwright
with sync_playwright() as manager:
    browser = manager.chromium.launch(headless=True, timeout=15000)
    browser.close()
"""
    try:
        subprocess.run(
            [str(python), "-c", probe], env=env, capture_output=True, timeout=25, check=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            "Falha ao iniciar Chromium headless. Verifique o headless shell e as "
            "bibliotecas do sistema e execute setup olmocr-bench."
        ) from error
    return version


def setup(workspace: Workspace, dataset=None):
    registry = load_registry(workspace)
    selected = registry if dataset is None else {dataset: registry[dataset]}
    if dataset is not None and selected[dataset]["evaluator"] is None:
        print(f"{dataset} não possui avaliador; nenhum ambiente precisa ser preparado.")
        return
    if not shutil.which("uv"):
        raise ValueError("Instale uv: https://docs.astral.sh/uv/getting-started/installation/")
    for dataset_id, dataset_spec in selected.items():
        spec = dataset_spec["evaluator"]
        if spec is None:
            continue
        repo = workspace.root / "vendor" / spec["directory"]
        if not repo.exists():
            repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", spec["url"], str(repo)], check=True)
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Preserve/resolva as alterações locais antes de setup: {repo}")
        if git(repo, "rev-parse", "HEAD") != spec["commit"]:
            subprocess.run(["git", "-C", str(repo), "fetch", "origin", spec["commit"]], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--detach", spec["commit"]], check=True
            )
        repo, _ = evaluator(workspace, dataset_id)
        if dataset_id == OLMOCR_DATASET:
            python = olmocr_python(workspace)
            env = uv_environment(workspace)
            if not python.is_file():
                subprocess.run(
                    ["uv", "venv", "--python", EVALUATION_PYTHON_VERSION, str(python.parents[1])],
                    check=True,
                    env=env,
                )
            check_olmocr_python(workspace, env)
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "sync",
                    "--python",
                    str(python),
                    str(workspace.root / OLMOCR_REQUIREMENTS),
                ],
                check=True,
                env=env,
            )
            subprocess.run(
                [str(python), "-m", "playwright", "install", "chromium"],
                check=True,
                env=olmocr_environment(workspace),
            )
    if dataset == OLMOCR_DATASET:
        print("Avaliador Ai2 e Chromium preparados.")
        return
    command = [
        "uv",
        "sync",
        "--project",
        str(workspace.root / "evaluation"),
        "--python",
        EVALUATION_PYTHON_VERSION,
    ]
    # Resolve once on a fresh checkout; preserve the local lock for subsequent runs.
    if (workspace.root / "evaluation/uv.lock").is_file():
        command.append("--frozen")
    subprocess.run(
        command,
        check=True,
        env=uv_environment(workspace),
    )
    print("Avaliadores e ambiente Python preparados com as versões fixadas.")


def validate_olmocr_packages(workspace, packages):
    """Check every exact pin using normalized Python distribution names."""

    def normalize(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    installed = {normalize(name): version for name, version in packages.items()}
    requirements = workspace.root / OLMOCR_REQUIREMENTS
    for line in requirements.read_text(encoding="utf-8").splitlines():
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        name, _, version = pin.partition("==")
        actual = installed.get(normalize(name))
        if not version or actual != version:
            raise ValueError(
                f"Ambiente Ai2 divergente: esperado {pin}, encontrado {actual or 'ausente'}; "
                "execute setup olmocr-bench."
            )


def runtime_versions(workspace: Workspace, profile, dataset=None, *, env=None):
    ai2 = dataset == OLMOCR_DATASET
    if ai2 and env is None:
        evaluator(workspace, dataset)
    python = olmocr_python(workspace) if ai2 else workspace.evaluation_python
    env = (
        env
        if env is not None
        else olmocr_environment(workspace)
        if ai2
        else (render_environment(workspace) if profile == "full" else os.environ.copy())
    )
    versions = {
        "python": check_olmocr_installation(workspace, env)
        if ai2
        else subprocess.check_output([str(python), "--version"], text=True, env=env).strip()
    }
    versions["packages"] = json.loads(
        subprocess.check_output(
            [
                str(python),
                "-c",
                "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()}))",
            ],
            text=True,
            env=env,
        )
    )
    if ai2:
        validate_olmocr_packages(workspace, versions["packages"])
    if profile == "full" and not ai2:
        render_lock = workspace.root / "evaluation/render-tools.lock.json"
        versions["render_environment"] = {
            key: env.get(key, "")
            for key in ("TEXMFHOME", "TEXINPUTS", "FONTCONFIG_FILE", "CDM_CJK_FONT")
        }
        if render_lock.is_file():
            versions["render_tools_lock_sha256"] = digest(render_lock)
            versions["local_render_artifacts"] = {
                item["path"]: digest(workspace.root / "data/tools" / item["path"])
                for item in required_artifacts(read(render_lock), dataset)
                if (workspace.root / "data/tools" / item["path"]).is_file()
            }
        for command in (("pdflatex", "--version"), ("gs", "--version"), ("magick", "--version")):
            if not shutil.which(command[0], path=env.get("PATH", "")):
                raise ValueError(
                    f"CDM requer {command[0]}; consulte evaluation/README.md ou use basic."
                )
            versions[command[0]] = subprocess.check_output(
                command, text=True, env=env
            ).splitlines()[0]
        if (
            not shutil.which("kpsewhich", path=env.get("PATH", ""))
            or subprocess.run(["kpsewhich", "CJK.sty"], capture_output=True, env=env).returncode
        ):
            raise ValueError(
                "CDM requer recursos CJK do TeX Live; use basic ou prepare o runtime oficial."
            )
        if dataset == "drdocbench-dev":
            if not shutil.which("node", path=env.get("PATH", "")):
                raise ValueError(
                    "CDM do Dr.DocBench requer Node.js; use basic ou prepare o runtime oficial."
                )
            versions["node"] = subprocess.check_output(
                ["node", "--version"], text=True, env=env
            ).strip()
    return versions
