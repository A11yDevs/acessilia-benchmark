from pathlib import Path

from acessilia_benchmark.services.evaluation import olmocr_cache_home


def test_katex_cache_is_private_and_removed_after_failure(tmp_path):
    import pytest

    with pytest.raises(RuntimeError):
        with olmocr_cache_home(tmp_path) as first:
            (Path(first) / "cache.db").write_bytes(b"modified")
            with olmocr_cache_home(tmp_path) as other:
                assert not (Path(other) / "cache.db").exists()
            raise RuntimeError("interrupted")
    assert not Path(first).exists()
    assert not Path(other).exists()


def test_pinned_package_excludes_local_python_files(workspace, tmp_path, monkeypatch):
    import subprocess
    import sys

    from acessilia_benchmark.services.runtime import export_olmocr, olmocr_environment

    repo = tmp_path / "checkout"
    package = repo / "olmocr"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"version = 'pinned'\n")
    (package / "required.py").write_bytes(b"required = True\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "olmocr"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "pin",
        ],
        cwd=repo,
        check=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    (repo / "sitecustomize.py").write_text("from pathlib import Path\nPath('unexpected').touch()")
    (package / "extra.py").touch()
    monkeypatch.setenv("PYTHONPATH", str(repo))
    env = olmocr_environment(workspace)
    assert "PYTHONPATH" not in env
    (repo / ".git/info/attributes").write_text(
        "olmocr/__init__.py text eol=crlf\nolmocr/required.py export-ignore\n"
    )
    target = tmp_path / "export"
    export_olmocr(repo, commit, target)
    assert (target / "olmocr/__init__.py").read_bytes() == b"version = 'pinned'\n"
    assert (target / "olmocr/required.py").read_bytes() == b"required = True\n"
    env["PYTHONPATH"] = str(target)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import olmocr, importlib.util; assert olmocr.version == 'pinned'; assert importlib.util.find_spec('olmocr.extra') is None",
        ],
        cwd=repo,
        env=env,
        check=True,
    )
    assert not (repo / "unexpected").exists()
