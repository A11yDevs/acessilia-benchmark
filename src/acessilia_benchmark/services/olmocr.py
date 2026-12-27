"""Stage frozen predictions for the Ai2 evaluator and read its official results."""

import html
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from ..core.olmocr import CANDIDATE, read_tests
from ..core.runs import bound_manifest, inference_evidence, inference_system
from ..io import digest, local_path, write
from ..processes import run_logged
from ..reporting import (
    add_remote_cache,
    processing_assessment,
    quality_runtime,
    runtime_formula_cases,
)
from .runtime import olmocr_python
from .visualization import olmocr_processing_lines, render_olmocr_html


def stage_inputs(destination, plan, stage, prediction_hashes):
    pdf_root = Path(plan["snapshot"]) / "bench_data/pdfs"
    selected = set()
    for case in plan["cases"]:
        source = Path(case["images"][0])
        relative = source.relative_to(pdf_root).as_posix()
        selected.add(relative)
        pdf = local_path(stage / "pdfs", relative)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, pdf)
        if digest(pdf) != plan["input_sha256"][str(source)]:
            raise ValueError(f"PDF copiado para o Ai2 diverge do plano: {relative}")
        prediction = local_path(stage / CANDIDATE, case["prediction"])
        prediction.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path(destination / "predictions", case["prediction"]), prediction)

    tests = {}
    existing_baselines = set()
    for path in sorted(map(Path, plan["reference_sha256"])):
        lines = []
        for row in read_tests(path, expected_sha256=plan["reference_sha256"][str(path)]):
            if row["pdf"] not in selected:
                continue
            if row["id"] in tests:
                raise ValueError(f"ID de teste Ai2 duplicado: {row['id']}")
            tests[row["id"]] = (row["pdf"], path.name)
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
            if row["type"] == "baseline":
                existing_baselines.add(row["pdf"])
        if lines:
            (stage / path.name).write_text("".join(lines), encoding="utf-8")
    for pdf in sorted(selected - existing_baselines):
        # The pinned Ai2 evaluator adds this assertion when the PDF has no baseline.
        test_id = f"{pdf}_baseline"
        if test_id in tests:
            raise ValueError(f"ID de baseline Ai2 duplicado: {test_id}")
        tests[test_id] = (pdf, "baseline")
    for case in plan["cases"]:
        name = case["prediction"]
        if digest(local_path(stage / CANDIDATE, name)) != prediction_hashes[name]:
            raise ValueError(f"Previsão copiada para o Ai2 diverge do manifesto: {name}")
    return tests


def group_counts(tests):
    return Counter(group for _, group in tests.values())


def case_metrics(tests, failures, by_group):
    if {group: row["tests"] for group, row in by_group.items()} != group_counts(tests):
        raise ValueError("Cobertura do avaliador Ai2 divergente das anotações da amostra.")
    failed_ids = set()
    failed_groups = Counter()
    failed_pdfs = Counter()
    for row in failures:
        test_id = row["id"]
        if test_id not in tests or test_id in failed_ids:
            raise ValueError(f"Falha Ai2 desconhecida ou duplicada: {test_id}")
        pdf, group = tests[test_id]
        if row["pdf"] != pdf:
            raise ValueError(f"PDF divergente para o teste Ai2: {test_id}")
        failed_ids.add(test_id)
        failed_groups[group] += 1
        failed_pdfs[pdf] += 1
    if any(failed_groups[g] != r["tests"] - r["passed"] for g, r in by_group.items()):
        raise ValueError("Contagem de falhas por grupo divergente do resumo oficial da Ai2.")
    totals = Counter(pdf for pdf, _ in tests.values())
    return {
        pdf.removesuffix(".pdf"): {"olmocr": {"pass_rate": (total - failed_pdfs[pdf]) / total}}
        for pdf, total in totals.items()
    }


def preflight(python, cwd, env):
    log = cwd / "evaluator-preflight.log"
    result = run_logged(
        [
            str(python),
            "-c",
            "from olmocr.bench.katex.render import render_equation; "
            "result = render_equation('x^2+1', use_cache=False)\n"
            "if not result or not result.spans or result.error:\n"
            "    raise RuntimeError(f'Falha na fórmula de controle: {result}')",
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
    # Count all candidate headers before parsing the score, including FAILED.
    headers = re.findall(
        rf"^[ \t]*{re.escape(CANDIDATE)}[ \t]*:[ \t]*Average Score:([^\n]*)", output, re.M
    )
    if len(headers) != 1:
        raise ValueError(f"Esperado um único resumo oficial para {CANDIDATE}.")
    score = re.fullmatch(
        r"([0-9]+\.[0-9])%(?: ± [0-9]+\.[0-9]%)?(?: \(average of per-JSONL scores\))?",
        headers[0].strip(),
    )
    if not score or not 0 <= float(score[1]) <= 100:
        raise ValueError(f"Score oficial inválido para {CANDIDATE}.")
    # Capture malformed percentages too, so a bad group cannot silently disappear.
    counts = re.findall(r"^ +([\w.]+) *: *([^()\r\n]*) \((\d+)/(\d+) tests\)", output, re.M)
    if not counts:
        raise ValueError("Resumo oficial sem score válido ou com cobertura divergente do plano.")
    by_group = {}
    for group, percentage, passed_text, total_text in counts:
        passed, total = int(passed_text), int(total_text)
        if group in by_group or total == 0 or passed > total:
            raise ValueError(
                "Resumo oficial sem score válido ou com cobertura divergente do plano."
            )
        # Match the pinned evaluator's one-decimal formatting, including ties.
        expected = f"{passed / total * 100:.1f}%"
        if percentage != expected:
            raise ValueError(
                f"Percentual oficial divergente no grupo {group}: "
                f"recebido {percentage!r}, esperado {expected} ({passed}/{total})."
            )
        by_group[group] = {"passed": passed, "tests": total}
    rate = sum(group["passed"] / group["tests"] for group in by_group.values()) / len(by_group)
    if abs(float(score[1]) - 100 * rate) > 0.05 + 1e-9:
        raise ValueError("Score oficial divergente da média das taxas de aprovação por grupo.")
    return 100 * rate, by_group


def _markdown_prediction_label(origin):
    label = " ".join((origin.get("label") or "").split()) or origin["kind"]
    # A longer delimiter keeps every backtick literal. Padding separates
    # delimiters from backticks at either end of the label.
    longest = max(map(len, re.findall(r"`+", label)), default=0)
    delimiter = "`" * (longest + 1)
    padding = " " if longest else ""
    return f"{delimiter}{padding}{label}{padding}{delimiter}"


def summarize(destination, plan, artifacts, tests, profile, binding):
    score, by_group = parse_official_summary(
        (artifacts / "evaluator.log").read_text(encoding="utf-8")
    )
    failed = artifacts / "failed-tests.jsonl"
    per_pdf = case_metrics(tests, read_tests(failed) if failed.is_file() else (), by_group)
    origin = binding["prediction_origin"]
    timings = None
    if origin["kind"] == "acessilia":
        evidence = inference_evidence(destination, bound_manifest(destination, binding))
        timings = evidence["cases"]
        system = inference_system(destination, evidence.get("system_sha256"))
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
        "case_metrics": per_pdf,
        "processing": processing_assessment(
            destination,
            plan,
            origin["kind"],
            rows=timings,
            formula_diagnostic_cases=runtime_formula_cases(destination, plan),
        ),
        "evaluation_status": "completed",
        "evaluation_binding": binding,
    }
    if timings is not None:
        summary["system"] = system
        summary["runtime"] = quality_runtime(timings)
        add_remote_cache(summary, timings)
    write(artifacts / "summary.json", summary)
    title = (
        "AUTOVERIFICAÇÃO DO olmOCR-Bench COM MARKDOWN SINTÉTICO — NÃO É SCORE DO ACESSILIA"
        if plan["fixture"]
        else "Avaliação oficial do olmOCR-Bench"
    )
    lines = [
        f"# {title}",
        "",
        f"{len(plan['cases'])} PDFs · perfil `{profile}` · previsões {_markdown_prediction_label(origin)}",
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
    lines += ["", "## Processamento e cache", ""]
    for line in olmocr_processing_lines(summary):
        escaped = re.sub(r"([\\*\[\]`])", r"\\\1", html.escape(" ".join(line.splitlines())))
        lines.append(f"- {escaped}")
    lines += ["", "[Saída do avaliador oficial](evaluator.log)"]
    if failed.is_file():
        lines += ["", "[Testes que falharam](failed-tests.jsonl)"]
    (artifacts / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (artifacts / "report.html").write_text(
        render_olmocr_html(summary, plan, title), encoding="utf-8"
    )
