from acessilia_benchmark.services.evaluation import olmocr_cache_home


def test_katex_cache_is_scoped_to_revision_and_runtime(workspace):
    versions = {"python": "3.11", "packages": {"playwright": "1", "lxml": "6"}}
    home = olmocr_cache_home(workspace, "first", versions)
    assert home.is_relative_to(workspace.root)
    assert home == olmocr_cache_home(workspace, "first", dict(reversed(versions.items())))
    assert home != olmocr_cache_home(workspace, "second", versions)
    versions["packages"]["playwright"] = "2"
    assert home != olmocr_cache_home(workspace, "first", versions)
