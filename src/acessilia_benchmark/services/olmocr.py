"""Stage frozen predictions for the Ai2 evaluator and read its official results."""

import json
import re
import shutil
from pathlib import Path

from ..core.olmocr import CANDIDATE, read_tests
from ..io import local_path, read, write
from ..processes import run_logged
from ..reporting import processing_assessment, quality_runtime, runtime_formula_cases
from .runtime import olmocr_python
from .visualization import render_olmocr_html


def stage_inputs(destination, plan, stage):
    pdf_root = Path(plan["snapshot"]) / "bench_data/pdfs"
    selected = set()
    for case in plan["cases"]:
        source = Path(case["images"][0])
        relative = source.relative_to(pdf_root).as_posix()
        selected.add(relative)
        pdf = local_path(stage / "pdfs", relative)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.symlink_to(source)
        prediction = local_path(stage / CANDIDATE, case["prediction"])
        prediction.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path(destination / "predictions", case["prediction"]), prediction)

    counts = {}
    existing_baselines = set()
    for path in sorted(map(Path, plan["reference_sha256"])):
        lines = []
        for row in read_tests(path):
            if row["pdf"] not in selected:
                continue
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
            if row["type"] == "baseline":
                existing_baselines.add(row["pdf"])
        if lines:
            (stage / path.name).write_text("".join(lines), encoding="utf-8")
            counts[path.name] = len(lines)
    generated_baselines = len(selected - existing_baselines)
    if generated_baselines:
        counts["baseline"] = generated_baselines
    return counts


def preflight(python, cwd, env):
    log = cwd / "evaluator-preflight.log"
    result = run_logged(
        [
            str(python),
            "-c",
            "from olmocr.bench.katex.render import render_equation; "
            "result = render_equation('x^2+1', use_cache=False); "
            "assert result and result.spans and not result.error, result",
        ],
        log,
        timeout=60,
        cwd=cwd,
        env=env,
    )
    if result.returncode:
        raise ValueError(f"KaTeX não renderizou a fórmula de controle. Veja {log}")


def command_for(workspace, spec, stage, artifacts):
    return [
        str(olmocr_python(workspace)),
        "-m",
        spec["entrypoint"],
        "--dir",
        str(stage),
        "--candidate",
        CANDIDATE,
        "--output_failed",
        str(artifacts / "failed-tests.jsonl"),
    ]


def parse_official_summary(output):
    score = re.search(rf"^{CANDIDATE}\s+: Average Score: (\d+(?:\.\d+)?)%", output, re.M)
    counts = re.findall(r"^ +([\w.]+) *: *[\d.]+% \((\d+)/(\d+) tests\)", output, re.M)
    by_group = {
        group: {"passed": int(passed), "tests": int(total)} for group, passed, total in counts
    }
    if (
        not score
        or not by_group
        or len(counts) != len(by_group)
        or any(
            not 0 <= group["passed"] <= group["tests"] or not group["tests"]
            for group in by_group.values()
        )
    ):
        raise ValueError("Resumo oficial sem score válido ou com cobertura divergente do plano.")
    rate = sum(group["passed"] / group["tests"] for group in by_group.values()) / len(by_group)
    if abs(float(score[1]) - 100 * rate) > 0.05 + 1e-9:
        raise ValueError("Score oficial divergente da média das taxas de aprovação por grupo.")
    return float(score[1]), by_group


def summarize(destination, plan, artifacts, expected, profile, binding):
    score, by_group = parse_official_summary(
        (artifacts / "evaluator.log").read_text(encoding="utf-8")
    )
    if {group: row["tests"] for group, row in by_group.items()} != expected:
        raise ValueError("Cobertura do avaliador Ai2 divergente das anotações da amostra.")
    failed = artifacts / "failed-tests.jsonl"
    failed_ids = [row["id"] for row in read_tests(failed)] if failed.is_file() else []
    if len(set(failed_ids)) != len(failed_ids) or len(failed_ids) != sum(
        row["tests"] - row["passed"] for row in by_group.values()
    ):
        raise ValueError("Contagem de falhas divergente do resumo oficial da Ai2.")
    origin = binding["prediction_origin"]
    summary = {
        "fixture": plan["fixture"],
        "profile": profile,
        "overall": score,
        "overall_details": {"protocol": "Ai2 olmOCR-Bench macro average", "value": score},
        "prediction_origin": origin,
        "coverage": {"cases": len(plan["cases"]), "unique_pages": plan["unique_pages"]},
        "metrics": {
            group: {"pass_rate": row["passed"] / row["tests"]} for group, row in by_group.items()
        },
        "by_group": by_group,
        "processing": processing_assessment(
            destination,
            plan,
            origin["kind"],
            formula_diagnostic_cases=runtime_formula_cases(destination, plan),
        ),
        "evaluation_status": "completed",
        "evaluation_binding": binding,
    }
    if origin["kind"] == "acessilia":
        summary["system"] = read(destination / "system.json")
        summary["runtime"] = quality_runtime(read(destination / "inference.json")["cases"])
    write(artifacts / "summary.json", summary)
    lines = [
        "# Avaliação oficial do olmOCR-Bench",
        "",
        f"{len(plan['cases'])} PDFs · perfil `{profile}` · previsões `{origin.get('label', origin['kind'])}`",
        f"Revisão do dataset `{plan['dataset_revision']}`.",
        "",
        f"**Score oficial da Ai2: {score:.1f}%**. Média das taxas de aprovação por grupo.",
        "",
        "| Grupo de testes | Aprovados | Total | Taxa |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group, row in sorted(by_group.items()):
        lines.append(
            f"| {group} | {row['passed']} | {row['tests']} | {row['passed'] / row['tests']:.1%} |"
        )
    lines += ["", "[Saída do avaliador oficial](evaluator.log)"]
    if failed.is_file():
        lines += ["", "[Testes que falharam](failed-tests.jsonl)"]
    (artifacts / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (artifacts / "report.html").write_text(render_olmocr_html(summary, plan), encoding="utf-8")
