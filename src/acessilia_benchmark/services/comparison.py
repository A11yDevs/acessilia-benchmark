"""Compare sealed evaluations of identical inputs and evaluator protocols."""

import json
import math
from collections import defaultdict
from pathlib import PurePosixPath

from ..core.olmocr import DATASET as OLMOCR_DATASET
from ..core.runs import (
    ISOLATED_CORE_CACHE,
    bound_manifest,
    dataset_signature,
    evaluation_binding,
    inference_evidence,
    inference_system,
    load_plan,
    require_isolated_core_cache,
    single_page,
    validate_predictions,
)
from ..core.scoring import dr_formula_scored_as_text
from ..io import digest, local_path, read, verify_seal, write
from ..reporting import account_cache_attempts


def _dr_reclassified_formulas(artifacts, artifact_hashes):
    files = [
        path
        for filename in artifact_hashes
        if (path := PurePosixPath(filename)).parent == PurePosixPath("result")
        and path.name.endswith("_text_block_result.json")
    ]
    if len(files) != 1:
        raise ValueError("Resultado de texto selado do Dr.DocBench ausente ou ambíguo.")
    by_window = defaultdict(set)
    for row in read(local_path(artifacts, files[0].as_posix())):
        if not dr_formula_scored_as_text(row):
            continue
        indices = row.get("gt_idx")
        image = row.get("img_id")
        if (
            not isinstance(image, str)
            or not isinstance(indices, list)
            or not indices
            or any(type(index) is not int or index < 0 for index in indices)
        ):
            raise ValueError("Índices de referência inválidos nas fórmulas reclassificadas.")
        by_window[image].update(indices)
    return by_window


def _load(workspace, name, profile):
    destination, plan = load_plan(workspace, name, check_lock=profile != "runtime")
    artifacts = destination / ("runtime-report" if profile == "runtime" else profile)
    verify_seal(artifacts / "summary.json")
    summary = read(artifacts / "summary.json")
    if summary.get("profile") != profile:
        raise ValueError("Perfil do relatório divergente.")
    timings = None
    if profile == "runtime":
        verify_seal(destination / "inference.json")
        evidence = read(destination / "inference.json")
        if summary["inference_sha256"] != digest(destination / "inference.json"):
            raise ValueError("Relatório runtime desatualizado.")
        if summary["plan_sha256"] != digest(destination / "plan.json"):
            raise ValueError("Relatório pertence a outro plano.")
        if summary.get("system") != inference_system(destination, evidence.get("system_sha256")):
            raise ValueError("Sistema do relatório divergente da inferência.")
        timings = [
            json.loads(line) for line in (destination / "timings.jsonl").read_text().splitlines()
        ]
        if timings != evidence["cases"]:
            raise ValueError("Tempos divergentes da inferência.")
    else:
        require_isolated_core_cache(destination)
        prediction_hashes = validate_predictions(destination, plan)
        verify_seal(artifacts / "execution.json")
        execution = read(artifacts / "execution.json")
        if execution["status"] != "ok" or not execution.get("artifacts_sha256"):
            raise ValueError("Avaliação sem evidência completa; execute uma nova avaliação.")
        for filename, expected in execution["artifacts_sha256"].items():
            if digest(local_path(artifacts, filename)) != expected:
                raise ValueError(f"Artefato de avaliação alterado: {filename}")
        binding = execution.get("evaluation_binding") or {}
        source_hashes = binding.get("benchmark_source_sha256")
        if (
            not source_hashes
            or binding
            != evaluation_binding(destination, plan, profile, source_hashes=source_hashes)
            or summary.get("evaluation_binding") != binding
        ):
            raise ValueError(
                "Avaliação não está vinculada ao plano, referências e manifesto desta rodada; "
                "prepare uma nova rodada e reavalie as previsões."
            )
        if binding["prediction_origin"]["kind"] == "acessilia":
            manifest = bound_manifest(destination, binding)
            hashes = manifest["evidence"]
            if (summary.get("system") or {}).get("engine") == "structure":
                timings = inference_evidence(destination, manifest)["cases"]
            if summary.get("system") != inference_system(destination, hashes["system.json"]):
                raise ValueError("Sistema do relatório divergente da inferência.")
        summary["evaluator_runtime"] = execution.get("runtime_versions")
        if execution["predictions_sha256"] != prediction_hashes:
            raise ValueError("Avaliação pertence a outras previsões.")
        if plan["dataset"] == "drdocbench-dev":
            summary["reclassified_formulas"] = _dr_reclassified_formulas(
                artifacts, execution["artifacts_sha256"]
            )
    if timings is not None and (summary.get("system") or {}).get("engine") == "structure":
        account_cache_attempts(summary, timings)
    return plan, summary


def _signature(plan, profile="full"):
    return {
        **dataset_signature(plan),
        "evaluator": plan["evaluator"],
        "lock": None if profile == "runtime" else plan["environment_lock_sha256"],
    }


def _unexpected_scored_cases(summary):
    unexpected = []
    coverage = summary.get("component_coverage", {})
    if not isinstance(coverage, dict):
        return unexpected
    for component, component_details in coverage.items():
        if not isinstance(component_details, dict):
            continue
        metrics = component_details.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for metric, details in metrics.items():
            if not isinstance(details, dict):
                continue
            case_ids = details.get("unexpected_scored_cases", [])
            if isinstance(case_ids, (list, tuple)):
                unexpected.extend(f"{component}/{metric}/{case_id}" for case_id in case_ids)
    return sorted(unexpected)


def _scored_unknown_reference_cases(summary):
    unknown = []
    coverage = summary.get("component_coverage", {})
    if not isinstance(coverage, dict):
        return unknown
    for component, component_details in coverage.items():
        if not isinstance(component_details, dict):
            continue
        metrics = component_details.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for metric, details in metrics.items():
            if not isinstance(details, dict):
                continue
            case_ids = details.get("scored_unknown_reference_cases", [])
            if isinstance(case_ids, (list, tuple)):
                unknown.extend(f"{component}/{metric}/{case_id}" for case_id in case_ids)
    return sorted(unknown)


def _metrics(summary):
    values = {}

    def walk(node, path, direction):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, (*path, key), direction)
        elif node is None:
            values["/".join(path)] = (None, direction)
        elif isinstance(node, (int, float)) and not isinstance(node, bool) and math.isfinite(node):
            values["/".join(path)] = (float(node), direction)
        else:
            raise ValueError(f"Métrica inválida: {'/'.join(path)}")

    if summary.get("overall") is not None:
        values["overall"] = (summary["overall"], 1)
    for component, metrics in summary["metrics"].items():
        for metric, value in metrics.items():
            if metric in {"Edit_dist", "TEDS", "CDM", "pass_rate"}:
                walk(value, (component, metric), -1 if metric == "Edit_dist" else 1)
    for group, details in summary.get("selection_groups", {}).items():
        for component, metrics in details["metrics"].items():
            for metric, detail in metrics.items():
                value = detail.get("value")
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Métrica inválida: selection_group/{group}/{component}/{metric}"
                    )
                direction = -1 if metric == "Edit_dist" else 1
                values_tuple = (None if value is None else float(value), direction)
                values_path = ("selection_group", group, component, metric)
                values_key = "/".join(values_path)
                if values_key in values:
                    raise ValueError(f"Métrica duplicada: {values_key}")
                values[values_key] = values_tuple
    for case_id, components in summary.get("case_metrics", {}).items():
        for component, metrics in components.items():
            for metric, value in metrics.items():
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"Métrica inválida: case/{case_id}/{component}/{metric}")
                direction = -1 if metric == "Edit_dist" else 1
                values[f"case/{case_id}/{component}/{metric}"] = (
                    None if value is None else float(value),
                    direction,
                )
    for document_id, details in summary.get("document_metrics", {}).items():
        for component, metrics in details.get("metrics", {}).items():
            for metric, value in metrics.items():
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Métrica inválida: document/{document_id}/{component}/{metric}"
                    )
                direction = -1 if metric == "Edit_dist" else 1
                values[f"document/{document_id}/{component}/{metric}"] = (
                    None if value is None else float(value),
                    direction,
                )
    return values


def _selection_group_coverage(summary):
    groups = {
        group: {
            component: {metric: detail["coverage"] for metric, detail in metrics.items()}
            for component, metrics in details["metrics"].items()
        }
        for group, details in summary.get("selection_groups", {}).items()
    }
    return groups


def _coverage_signature(summary):
    return {
        component: {
            metric: {
                "applicable_cases": details["applicable_cases"],
                "scored_applicable_cases": metric_details["scored_applicable_cases"],
                "unscored_applicable_cases": metric_details["unscored_applicable_cases"],
            }
            for metric, metric_details in details["metrics"].items()
        }
        for component, details in summary.get("component_coverage", {}).items()
    }


def _document_coverage_signature(summary):
    return {
        document_id: details.get("metric_coverage", {})
        for document_id, details in summary.get("document_metrics", {}).items()
    }


def _case_highlights(metrics, tolerance, limit=5):
    by_case = {}
    for key, item in metrics.items():
        if not key.startswith("case/"):
            continue
        case_id, component, metric = key.removeprefix("case/").rsplit("/", 2)
        by_case.setdefault(case_id, {})[f"{component}/{metric}"] = item
    ranked = []
    for case_id, details in by_case.items():
        gains = [
            item["gain_points"] for item in details.values() if item.get("gain_points") is not None
        ]
        if gains:
            ranked.append(
                {
                    "case_id": case_id,
                    "mean_gain_points": sum(gains) / len(gains),
                    "metrics": details,
                }
            )
    regressions = sorted(
        (item for item in ranked if item["mean_gain_points"] < -tolerance),
        key=lambda item: (item["mean_gain_points"], item["case_id"]),
    )[:limit]
    improvements = sorted(
        (item for item in ranked if item["mean_gain_points"] > tolerance),
        key=lambda item: (-item["mean_gain_points"], item["case_id"]),
    )[:limit]
    return {
        "aggregation": "unweighted_mean_of_finite_case_metric_gains",
        "largest_regressions": regressions,
        "largest_improvements": improvements,
    }


def _remote_cache_warning(cache, other):
    reasons = []
    policy = cache.get("requested_use_remote_cache")
    if cache.get("mixed_policy"):
        reasons.append("políticas diferentes na mesma rodada")
    elif not isinstance(policy, bool):
        reasons.append("política desconhecida")
    elif other is not None and other is not policy:
        reasons.append("políticas diferentes entre rodadas")
    if cache.get("hits"):
        reasons.append(f"respostas reutilizadas = {cache['hits']}")
    if cache.get("unknown"):
        reasons.append("tentativas sem informação de reutilização")
    if reasons:
        return (
            "Cache remoto de structure: "
            + ", ".join(reasons)
            + ". Revise os tempos antes de comparar."
        )
    return None


def compare(
    workspace, base, candidate, profile="full", tolerance=0.0, output=None, html_output=None
):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerância deve ser finita e >= 0.")
    left_plan, left = _load(workspace, base, profile)
    right_plan, right = _load(workspace, candidate, profile)
    if _signature(left_plan, profile) != _signature(right_plan, profile):
        raise ValueError(
            "Rodadas incompatíveis: dataset, amostra, referências ou avaliador diferem."
        )
    result = {
        "base": base,
        "candidate": candidate,
        "dataset": left_plan["dataset"],
        "dataset_revision": left_plan["dataset_revision"],
        "profile": profile,
        "unit": "page" if single_page(left_plan["dataset"]) else "window",
        "window_size": left_plan["window_size"],
        "evaluator": left_plan["evaluator"],
        "protocol": left.get("overall_details", {}).get("protocol"),
        "component_coverage": {
            "base": left.get("component_coverage", {}),
            "candidate": right.get("component_coverage", {}),
        },
        "case_coverage": {
            "base": left.get("case_coverage", {}),
            "candidate": right.get("case_coverage", {}),
        },
        "document_metrics": {
            "base": left.get("document_metrics", {}),
            "candidate": right.get("document_metrics", {}),
        },
        "fixture": left_plan["fixture"],
        "selection": left_plan.get("selection"),
        "tolerance": tolerance,
        "leaderboard_comparable": False,
        "quality_regressions": [],
        "metrics": {},
        "runtime": {"base": left.get("runtime"), "candidate": right.get("runtime")},
        "runtime_deltas": {},
        "systems": {"base": left.get("system"), "candidate": right.get("system")},
        "prediction_origins": {
            "base": left.get("prediction_origin"),
            "candidate": right.get("prediction_origin"),
        },
        "processing": {
            "base": left.get("processing", {"status": "unknown"}),
            "candidate": right.get("processing", {"status": "unknown"}),
        },
    }
    result["processing_review"] = any(
        item.get("status") in {"reported_warnings", "unknown", "not_available"}
        for item in result["processing"].values()
    )
    for key in (
        "total_seconds",
        "p50_seconds_per_window",
        "p95_seconds_per_window",
        "failures",
        "timeouts",
        "inference_calls",
        "uncertain_calls",
        "failed_calls",
        "success_rate",
        "successful_pages_per_minute",
        "processed_pages_per_minute",
    ):
        before = (left.get("runtime") or {}).get(key)
        after = (right.get("runtime") or {}).get(key)
        if before is not None and after is not None:
            result["runtime_deltas"][key] = after - before
    base_failures = (left.get("runtime") or {}).get("failures_by_kind")
    candidate_failures = (right.get("runtime") or {}).get("failures_by_kind")
    if isinstance(base_failures, dict) and isinstance(candidate_failures, dict):
        result["runtime_deltas"]["failures_by_kind"] = {
            kind: candidate_failures.get(kind, 0) - base_failures.get(kind, 0)
            for kind in sorted(base_failures.keys() | candidate_failures.keys())
        }
    if profile != "runtime":
        if left_plan["dataset"] == OLMOCR_DATASET:
            expected = {case["id"] for case in left_plan["cases"]}
            for summary in (left, right):
                if set(summary.get("case_metrics", {})) != expected:
                    raise ValueError(
                        "Métricas por PDF incompletas. Reavalie em novas rodadas olmOCR "
                        "sem sobrescrever as originais. Consulte evaluation/README.md."
                    )
        unexpected = {
            label: _unexpected_scored_cases(summary)
            for label, summary in (("base", left), ("candidate", right))
        }
        if any(unexpected.values()):
            details = "; ".join(
                f"{label}: {', '.join(cases[:3])}" for label, cases in unexpected.items() if cases
            )
            raise ValueError(
                "Scores inesperados para componentes não aplicáveis; "
                f"comparação de qualidade recusada ({details})."
            )
        unknown_references = {
            label: _scored_unknown_reference_cases(summary)
            for label, summary in (("base", left), ("candidate", right))
        }
        if any(unknown_references.values()):
            details = "; ".join(
                f"{label}: {', '.join(cases[:3])}"
                for label, cases in unknown_references.items()
                if cases
            )
            raise ValueError(
                "Scores em casos com referência desconhecida; "
                f"comparação de qualidade recusada ({details})."
            )
        if (left["coverage"].get("cases"), left["coverage"].get("unique_pages")) != (
            right["coverage"].get("cases"),
            right["coverage"].get("unique_pages"),
        ):
            raise ValueError("Cobertura pontuada difere; comparação de qualidade recusada.")
        if left.get("reclassified_formulas") != right.get("reclassified_formulas"):
            raise ValueError("Cobertura de fórmulas reclassificadas difere entre as rodadas.")
        if _coverage_signature(left) != _coverage_signature(right):
            raise ValueError("Denominadores/cobertura por componente diferem; comparação recusada.")
        if _document_coverage_signature(left) != _document_coverage_signature(right):
            raise ValueError("Denominadores/cobertura por documento diferem; comparação recusada.")
        if _selection_group_coverage(left) != _selection_group_coverage(right):
            raise ValueError("Cobertura de métricas por grupo de seleção difere.")
        if {key: row["tests"] for key, row in left.get("by_group", {}).items()} != {
            key: row["tests"] for key, row in right.get("by_group", {}).items()
        }:
            raise ValueError("A contagem de testes por grupo difere entre as rodadas.")
        if left["overall_details"]["protocol"] != right["overall_details"]["protocol"]:
            raise ValueError("Protocolos Overall diferentes.")
        if left.get("evaluator_runtime") != right.get("evaluator_runtime"):
            raise ValueError("Versões do ambiente de avaliação diferentes.")
        source_hashes = left.get("evaluation_binding", {}).get("benchmark_source_sha256")
        if source_hashes != right.get("evaluation_binding", {}).get("benchmark_source_sha256"):
            raise ValueError("Versões do código de avaliação do Benchmark diferentes.")
        result["evaluator_runtime"] = left.get("evaluator_runtime")
        result["evaluation_bindings"] = {
            "base": left.get("evaluation_binding"),
            "candidate": right.get("evaluation_binding"),
        }
        left_cases = left["overall_details"].get("case_scores", {})
        right_cases = right["overall_details"].get("case_scores", {})
        if {k: sorted(v["components"]) for k, v in left_cases.items()} != {
            k: sorted(v["components"]) for k, v in right_cases.items()
        }:
            raise ValueError("Cobertura de componentes por caso difere.")
        a, b = _metrics(left), _metrics(right)
        if not any(value is not None for value, _ in a.values()):
            raise ValueError("Nenhuma métrica finita para comparar.")
        if a.keys() != b.keys():
            raise ValueError("Componentes de métricas diferentes; não omita métricas ausentes.")
        for key, (before, direction) in a.items():
            after = b[key][0]
            if (before is None) != (after is None):
                raise ValueError(f"Métrica perdeu/ganhou cobertura: {key}")
            delta = None if before is None else after - before
            # Overall is in percentage points; official component metrics are fractions.
            gain = (
                None
                if delta is None
                else round(delta * direction * (1 if key == "overall" else 100), 12)
            )
            result["metrics"][key] = {
                "base": before,
                "candidate": after,
                "delta": delta,
                "gain_points": gain,
            }
            if gain is not None and gain < -tolerance:
                result["quality_regressions"].append(key)
        result["case_highlights"] = _case_highlights(result["metrics"], tolerance)
        result["verdict"] = "regressed" if result["quality_regressions"] else "no_regression"
        result["scope"] = "Mesma amostra local; não é aceite tune/holdout nem ranking oficial."
    else:
        result["case_highlights"] = {
            "aggregation": "unweighted_mean_of_finite_case_metric_gains",
            "largest_regressions": [],
            "largest_improvements": [],
        }
        result["verdict"] = "runtime_only"
        result["scope"] = "Inclui tentativas, falhas e retomadas; não avalia qualidade."
    result["cache_warnings"] = {}
    for side, system in result["systems"].items():
        if profile != "runtime" and (not system or not result["runtime"][side]):
            continue
        if system.get("engine") == "structure":
            other = "candidate" if side == "base" else "base"
            cache = result["runtime"][side].get("remote_cache", {})
            peer = (result["runtime"][other] or {}).get("remote_cache", {})
            warning = _remote_cache_warning(cache, peer.get("requested_use_remote_cache"))
            if warning:
                result["processing_review"] = True
                result["cache_warnings"][side] = warning
            continue
        if profile == "runtime" and (
            system.get("engine") != "pipeline" or system.get("cache") != ISOLATED_CORE_CACHE
        ):
            result["processing_review"] = True
            result["cache_warnings"][side] = (
                "Cache do Core legado ou sem isolamento comprovado. "
                "Os tempos podem incluir respostas reutilizadas. "
                "Repita a inferência antes de comparar desempenho."
            )
    runs_root = (workspace.root / "runs").resolve()
    if output:
        output = output.expanduser().absolute()
        if output.exists() or output.resolve().is_relative_to(runs_root):
            raise ValueError("Escolha um arquivo novo fora de runs/ para preservar as evidências.")
    if html_output:
        html_output = html_output.expanduser().absolute()
        if html_output.exists() or html_output.resolve().is_relative_to(runs_root):
            raise ValueError(
                "Escolha um arquivo HTML novo fora de runs/ para preservar as evidências."
            )
    if output is not None and html_output is not None:
        json_path, html_path = output.resolve(), html_output.resolve()
        if json_path.is_relative_to(html_path) or html_path.is_relative_to(json_path):
            raise ValueError("Os caminhos de saída de JSON e HTML se sobrepõem.")
    if output:
        write(output, result)
    if html_output:
        from .visualization import write_comparison_html

        write_comparison_html(html_output, result)
    return result
