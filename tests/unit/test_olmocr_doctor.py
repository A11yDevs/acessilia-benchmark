from acessilia_benchmark.services import doctor


def test_selective_doctor_only_requires_ai2_environment(workspace, monkeypatch):
    ai2 = doctor.OLMOCR_DATASET
    spec = {"revision": "fixture", "evaluator": {"commit": "test"}}
    monkeypatch.setattr(doctor, "load_registry", lambda _: {ai2: spec, "omnidocbench": spec})
    monkeypatch.setattr(doctor, "check_toolbox", lambda *_: {"ok": False})
    monkeypatch.setattr(doctor, "evaluator", lambda *_: (workspace.root, spec["evaluator"]))
    monkeypatch.setattr(doctor, "runtime_versions", lambda *a, **kw: {})

    def check(dataset=None):
        return doctor.diagnose(workspace, None, None, None, dataset)

    result = check(ai2)
    assert result["ready_for_evaluation"]
    assert not result["evaluation_python"]
    assert list(result["evaluators"]) == list(result["datasets"]) == [ai2]
    assert not check("omnidocbench")["ready_for_evaluation"]
    assert not check()["ready_for_evaluation"]

    def broken(*args, **kwargs):
        raise ValueError("lxml ausente")

    monkeypatch.setattr(doctor, "runtime_versions", broken)
    result = check(ai2)
    assert not result["ready_for_evaluation"]
    assert result["evaluators"][ai2]["error"] == "lxml ausente"
