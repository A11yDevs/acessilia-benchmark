"""Normalize metric results and build quantitative and qualitative reports."""

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.parse import quote

from .core import dr_selection, olmocr
from .core.runs import bound_manifest, inference_evidence, inference_system, run_reference_hashes
from .core.scoring import dr_formula_scored_as_text, overall_details, unit_score
from .io import digest, local_path, read, write
from .services.visualization import render_evaluation_html


def processing_assessment(
    destination, plan, origin, rows=None, formula_page_stems=(), formula_diagnostic_cases=()
):
    """Surface reported diagnostics without treating absent warnings as proof of success."""
    if origin != "acessilia":
        return {"status": "not_available", "cases": [], "origin": origin}
    by_id = {row["id"]: row for row in rows} if rows is not None else None
    cases = []
    for case in plan["cases"]:
        row = by_id.get(case["id"]) if by_id is not None else None
        if by_id is not None and (row is None or row.get("status") != "ok"):
            continue
        path = local_path(destination / "predictions", case["prediction"]).with_suffix(
            ".metadata.json"
        )
        if not path.is_file():
            if row is not None and row.get("metadata_sha256") is not None:
                raise ValueError(f"Metadados de inferência ausentes: {case['id']}")
            cases.append({"id": case["id"], "status": "unknown"})
            continue
        content = path.read_bytes()
        if row is not None and hashlib.sha256(content).hexdigest() != row.get("metadata_sha256"):
            raise ValueError(f"Metadados de inferência alterados: {case['id']}")
        metadata = json.loads(content.decode("utf-8"))
        warnings = metadata.get("technical_warnings")
        valid_warnings = isinstance(warnings, list) and all(
            isinstance(item, str) for item in warnings
        )
        diagnostics = metadata.get("processing_diagnostics")
        signals = []
        case_stems = {
            Path(case["prediction"]).stem,
            Path(str(case["id"])).stem,
            *(Path(image).stem for image in case.get("images", [])),
        }
        formula_diagnostics_missing = (
            case["id"] in formula_diagnostic_cases
            or any(
                _same_page_stem(case_stem, formula_stem)
                for case_stem in case_stems
                for formula_stem in formula_page_stems
            )
        ) and (
            not isinstance(diagnostics, dict) or diagnostics.get("pddl_formula_diagnostics") is None
        )
        if formula_diagnostics_missing:
            signals.append("formula_diagnostics_unavailable")
        if isinstance(diagnostics, dict):
            if diagnostics.get("pddl_unsatisfied_obligations"):
                signals.append("unsatisfied_obligations")
            formula = diagnostics.get("pddl_formula_diagnostics")
            if isinstance(formula, dict):
                if _positive_count(formula.get("vision_fallbacks")):
                    signals.append("formula_vision_fallback")
                if _positive_count(formula.get("unrecognized")):
                    signals.append("formulas_unrecognized")
            limits = diagnostics.get("pddl_external_provider_limits")
            if isinstance(limits, dict) and any(
                _positive_count(value) for value in limits.values()
            ):
                signals.append("external_provider_limits")
            visual = diagnostics.get("pddl_visual_failures")
            if isinstance(visual, dict) and any(
                isinstance(counts, dict) and any(counts.values()) for counts in visual.values()
            ):
                signals.append("visual_failures")
            if diagnostics.get("pddl_extraction_degraded") is True:
                signals.append("extraction_degraded")
            fusion = diagnostics.get("pddl_fusion")
            if isinstance(fusion, dict) and fusion.get("status") == "degraded":
                signals.append("degraded_fusion")
            inspection = diagnostics.get("pddl_media_inspection")
            if isinstance(inspection, dict) and inspection.get("status") == "failed":
                signals.append("media_inspection_failed")
        cases.append(
            {
                "id": case["id"],
                "status": (
                    "unknown"
                    if formula_diagnostics_missing
                    else "reported_warnings"
                    if (valid_warnings and warnings)
                    or any(signal != "formula_diagnostics_unavailable" for signal in signals)
                    else "no_reported_warnings"
                    if valid_warnings
                    else "unknown"
                ),
                "warnings": warnings if valid_warnings else None,
                "signals": signals,
                "diagnostics": diagnostics if isinstance(diagnostics, dict) else None,
            }
        )
        execution = metadata.get("structure_execution")
        if row is not None and isinstance(execution, dict):
            policy = execution.get("requested_use_remote_cache")
            provenance = execution.get("provenance")
            hit = provenance.get("cache_hit") if isinstance(provenance, dict) else None
            cases[-1]["remote_cache"] = {
                "requested_use_remote_cache": policy if isinstance(policy, bool) else None,
                "cache_hit": hit if isinstance(hit, bool) else None,
            }
    status = (
        "unknown"
        if len(cases) != len(plan["cases"]) or any(c["status"] == "unknown" for c in cases)
        else "reported_warnings"
        if any(c["status"] == "reported_warnings" for c in cases)
        else "no_reported_warnings"
    )
    return {"status": status, "cases": cases, "origin": origin}


def _reference_pages(destination, case, load_reference, dataset, case_index):
    """Load reference records for the case when the frozen plan identifies them."""
    if dataset == "omnidocbench":
        pages = load_reference(destination / "ground-truth.json")
        # Before reference_index existed, prepare wrote pages in sealed plan order.
        index = case.get("reference_index", case_index)
        if pages is None or type(index) is not int or not 0 <= index < len(pages):
            return None
        page = pages[index]
        info = page.get("page_info") if isinstance(page, dict) else None
        image = info.get("image_path") if isinstance(info, dict) else None
        images = case.get("images", [])
        if (
            not isinstance(image, str)
            or len(images) != 1
            or Path(image).name != Path(images[0]).name
        ):
            return None
        return [page]
    references = case.get("references")
    if isinstance(references, list) and references:
        pages = []
        for reference in references:
            value = load_reference(Path(reference))
            if value is None:
                return None
            pages.extend(value)
        return pages
    return None


def _case_aliases(plan):
    prediction_aliases = defaultdict(set)
    image_aliases = defaultdict(set)
    for case in plan.get("cases", []):
        case_id = _case_id(case)
        prediction_aliases[Path(case["prediction"]).stem].add(case_id)
        prediction_aliases[Path(case_id).stem].add(case_id)
        for image in case.get("images", []):
            image_aliases[Path(image).stem].add(case_id)
    return prediction_aliases, image_aliases


def _case_id(case):
    return case.get("id") or Path(case.get("prediction", "case")).stem


def _case_target(identifier, prediction_aliases, image_aliases):
    stem = Path(str(identifier)).stem
    targets = prediction_aliases.get(stem) or image_aliases.get(stem, set())
    if len(targets) != 1:
        raise ValueError(f"Identificador do avaliador ausente no plano ou ambíguo: {identifier!r}.")
    return next(iter(targets))


def _reference_applicability(pages, dataset):
    if pages is None or any(
        not isinstance(page, dict) or not isinstance(page.get("layout_dets"), list)
        for page in pages
    ):
        return None
    omni = dataset == "omnidocbench"
    text_categories = {"text_block", "title", "code_txt", "code_txt_caption", "reference"}
    order_categories = text_categories | {"table", "equation_isolated"} if omni else text_categories
    blocks = [
        block
        for page in pages
        for block in page["layout_dets"]
        if isinstance(block, dict) and not (omni and block.get("ignore"))
    ]
    categories = {block.get("category_type") for block in blocks}
    return {
        "text_block": bool(categories & text_categories),
        "table": "table" in categories,
        "display_formula": "equation_isolated" in categories,
        "reading_order": any(
            block.get("category_type") in order_categories and type(block.get("order")) is int
            for block in blocks
        ),
    }


def _case_quality_summary(destination, plan, artifacts, profile):
    """Report metric coverage by component and case without treating gaps as zero."""
    component_metrics = {
        "text_block": ("Edit_dist",),
        "table": ("TEDS", "Edit_dist"),
        "display_formula": ("Edit_dist", "CDM") if profile == "full" else ("Edit_dist",),
        "reading_order": ("Edit_dist",),
    }
    case_metrics = {_case_id(case): {} for case in plan.get("cases", [])}
    case_details = {}
    dataset = plan.get("dataset")
    prediction_aliases, image_aliases = _case_aliases(plan)
    references = {}
    reference_hashes = run_reference_hashes(destination, plan)

    def load_reference(path):
        if path not in references:
            expected = reference_hashes.get(str(path))
            value = read(path) if expected and path.is_file() and digest(path) == expected else None
            references[path] = value if isinstance(value, list) else None
        return references[path]

    for index, case in enumerate(plan.get("cases", [])):
        case_id = _case_id(case)
        prediction = local_path(destination / "predictions", case["prediction"])
        exists = prediction.is_file()
        empty = exists and not prediction.read_text(encoding="utf-8").strip()
        pages = _reference_pages(destination, case, load_reference, dataset, index)
        applicability = _reference_applicability(pages, dataset)
        case_details[case_id] = {
            "prediction": "missing" if not exists else "empty" if empty else "present",
            "reference": "available" if pages is not None else "unknown",
            "applicable": applicability,
            "metrics": {},
        }

    observed = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    result_dir = artifacts / "result"
    for component, metric_names in component_metrics.items():
        page_files = list(result_dir.glob(f"*_{component}_per_page_edit.json"))
        if len(page_files) > 1:
            raise ValueError(f"Métricas por página ambíguas: {component}.")
        page_metrics = {}
        if page_files:
            values = read(page_files[0])
            if not isinstance(values, dict):
                raise ValueError(f"Métricas por página inválidas: {component}.")
            page_metrics = values
            for identifier, value in values.items():
                number = unit_score(value, f"{component}/Edit_dist/{identifier}")
                if number is None:
                    continue
                case_id = _case_target(identifier, prediction_aliases, image_aliases)
                observed[case_id][component]["Edit_dist"].append(number)

        files = list(result_dir.glob(f"*_{component}_result.json"))
        if len(files) > 1:
            raise ValueError(f"Artefatos de componente ambíguos: {component}.")
        if not files:
            continue
        rows = read(files[0])
        if not isinstance(rows, list):
            raise ValueError(f"Artefatos de componente inválidos: {component}.")
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (
                dataset == "drdocbench-dev"
                and component == "text_block"
                and dr_formula_scored_as_text(row)
            ):
                case_id = _case_target(row.get("img_id", ""), prediction_aliases, image_aliases)
                applicable = case_details[case_id]["applicable"]
                if applicable is not None and applicable["display_formula"]:
                    applicable["text_block"] = True
            row_metrics = row.get("metric")
            if not isinstance(row_metrics, dict):
                continue
            for metric in metric_names:
                if metric == "Edit_dist" and page_metrics:
                    continue
                number = unit_score(
                    row_metrics.get(metric),
                    f"{component}/{metric}",
                    minimum=-1 if metric == "TEDS" else 0,
                )
                if number is None:
                    continue
                case_id = _case_target(row.get("img_id", ""), prediction_aliases, image_aliases)
                observed[case_id][component][metric].append(number)

    for case_id, components in observed.items():
        for component, values in components.items():
            case_metrics[case_id][component] = {
                metric: mean(scores) for metric, scores in values.items() if scores
            }
    for case_id, details in case_details.items():
        applicability = details["applicable"]
        if applicability is None:
            continue
        for component, metric_names in component_metrics.items():
            if applicability[component]:
                component_values = case_metrics[case_id].setdefault(component, {})
                for metric in metric_names:
                    component_values.setdefault(metric, None)
    for case_id, details in case_details.items():
        scores = case_metrics[case_id]
        applicability = details["applicable"]
        for component, metrics in scores.items():
            for metric, value in metrics.items():
                if value is not None:
                    state = (
                        "scored_unknown_reference"
                        if applicability is None
                        else "scored"
                        if applicability[component]
                        else "unexpected_score"
                    )
                    details["metrics"].setdefault(component, {})[metric] = state
        for component, metric_names in component_metrics.items():
            if applicability is None:
                continue
            for metric in metric_names:
                if applicability[component] and scores.get(component, {}).get(metric) is None:
                    details["metrics"].setdefault(component, {})[metric] = (
                        "empty_prediction_unscored"
                        if details["prediction"] == "empty"
                        else "applicable_unscored"
                    )
                elif not applicability[component]:
                    details["metrics"].setdefault(component, {})[metric] = "not_applicable"

    coverage = {}
    for component, metric_names in component_metrics.items():
        applicable_ids = {
            case_id
            for case_id, details in case_details.items()
            if details["applicable"] is not None and details["applicable"][component]
        }
        component_report = {
            "expected_cases": len(case_details),
            "reference_cases": sum(
                details["reference"] == "available" for details in case_details.values()
            ),
            "unknown_reference_cases": sum(
                details["reference"] == "unknown" for details in case_details.values()
            ),
            "applicable_cases": len(applicable_ids),
            "not_applicable_cases": sum(
                details["applicable"] is not None and not details["applicable"][component]
                for details in case_details.values()
            ),
            "prediction_cases": sum(
                details["prediction"] != "missing" for details in case_details.values()
            ),
            "empty_prediction_cases": sum(
                details["prediction"] == "empty" for details in case_details.values()
            ),
            "metrics": {},
        }
        for metric in metric_names:
            scored = [
                case_id
                for case_id in case_details
                if case_metrics[case_id].get(component, {}).get(metric) is not None
            ]
            scored_applicable = applicable_ids.intersection(scored)
            unscored_applicable = sorted(applicable_ids - scored_applicable)
            component_report["metrics"][metric] = {
                "scored_cases": len(scored),
                "unscored_applicable_cases": unscored_applicable,
                "scored_applicable_cases": len(scored_applicable),
                "unexpected_scored_cases": [
                    case_id
                    for case_id in scored
                    if case_details[case_id]["applicable"] is not None
                    and not case_details[case_id]["applicable"][component]
                ],
                "scored_unknown_reference_cases": [
                    case_id for case_id in scored if case_details[case_id]["applicable"] is None
                ],
                "coverage": len(scored_applicable) / len(applicable_ids)
                if applicable_ids
                else None,
            }
        coverage[component] = component_report

    document_cases = defaultdict(list)
    for case in plan.get("cases", []):
        document_id = case.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            continue
        document_cases[document_id].append(case)

    document_metrics = {}
    for document_id, cases in document_cases.items():
        metrics_by_component = {}
        coverage_by_component = {}
        for component, metric_names in component_metrics.items():
            metrics_by_component[component] = {}
            coverage_by_component[component] = {}
            applicable_cases = [
                case
                for case in cases
                if case_details[_case_id(case)]["applicable"] is not None
                and case_details[_case_id(case)]["applicable"][component]
            ]
            for metric in metric_names:
                values = [
                    case_metrics[_case_id(case)].get(component, {}).get(metric)
                    for case in applicable_cases
                ]
                scored_values = [value for value in values if value is not None]
                denominator = len(applicable_cases)
                metrics_by_component[component][metric] = (
                    mean(scored_values) if scored_values else None
                )
                coverage_by_component[component][metric] = {
                    "applicable_cases": denominator,
                    "scored_applicable_cases": len(scored_values),
                    "coverage": len(scored_values) / denominator if denominator else None,
                }
        document_metrics[document_id] = {
            "case_count": len(cases),
            "metrics": metrics_by_component,
            "metric_coverage": coverage_by_component,
        }
    return coverage, case_metrics, case_details, document_metrics


def account_cache_attempts(summary, timings):
    """Only successful final attempts have metadata, even in older sealed reports."""
    cache = (summary.get("runtime") or {}).get("remote_cache")
    if cache:
        attempts = sum(row.get("attempts", 1) for row in timings)
        cache["unknown"] = attempts - cache["hits"] - cache["misses"]


def add_remote_cache(summary, timings):
    if (summary["system"] or {}).get("engine") == "structure":
        observations = [case.get("remote_cache", {}) for case in summary["processing"]["cases"]]
        policies = [item.get("requested_use_remote_cache") for item in observations]
        hits = [item.get("cache_hit") for item in observations]
        summary["runtime"]["remote_cache"] = {
            "requested_use_remote_cache": policies[0] if len(set(policies)) == 1 else None,
            "mixed_policy": True in policies and False in policies,
            "hits": hits.count(True),
            "misses": hits.count(False),
        }
        account_cache_attempts(summary, timings)


def _uncertain_calls(timings):
    """Count launches that may have occurred before a crash."""
    return sum(row.get("uncertain_attempts", 0) for row in timings)


def quality_runtime(timings):
    seconds = sorted(row["seconds"] for row in timings)
    if not seconds:
        raise ValueError("Tempos de inferência vazios.")
    total = sum(seconds)
    return {
        "cases": len(timings),
        "uncertain_calls": _uncertain_calls(timings),
        "failures": sum(t["status"] != "ok" for t in timings),
        "total_seconds": total,
        "p50_seconds_per_window": seconds[math.ceil(len(seconds) * 0.5) - 1],
        "p95_seconds_per_window": seconds[math.ceil(len(seconds) * 0.95) - 1],
        "processed_pages_per_minute": sum(t["pages"] for t in timings) * 60 / total
        if total > 0
        else None,
        "failures_by_kind": _failure_counts(timings),
    }


def summarize(destination, plan, artifacts, metrics, profile, evaluation_binding=None):
    manifest_path = destination / "prediction-manifest.json"
    if evaluation_binding is not None:
        manifest = bound_manifest(destination, evaluation_binding)
    else:
        manifest = read(manifest_path) if manifest_path.is_file() else {}
    origin = manifest.get("origin", {"kind": "unknown"})
    aggregation = overall_details(metrics, plan["dataset"], profile, artifacts, plan["cases"])
    overall = aggregation["value"]
    summary = {
        "fixture": plan["fixture"],
        "profile": profile,
        "overall": overall,
        "overall_details": aggregation,
        "prediction_origin": origin,
        "coverage": {"cases": len(plan["cases"]), "unique_pages": plan["unique_pages"]},
        "metrics": {
            name: metrics.get(name, {}).get("all", {})
            for name in ("text_block", "table", "display_formula", "reading_order")
        },
        "evaluation_status": "completed",
    }
    if evaluation_binding is not None:
        summary["evaluation_binding"] = evaluation_binding
    component_coverage, case_metrics, case_coverage, document_metrics = _case_quality_summary(
        destination, plan, artifacts, profile
    )
    summary["component_coverage"] = component_coverage
    summary["case_metrics"] = case_metrics
    summary["case_coverage"] = case_coverage
    if document_metrics:
        summary["document_metrics"] = document_metrics
    selection_groups = _selection_group_summary(
        plan, case_metrics, case_coverage, component_coverage
    )
    if plan.get("selection") and plan["dataset"] == dr_selection.DATASET:
        summary["selection_design"] = plan["selection"] | {
            "documents": len({case["document_id"] for case in plan["cases"]}),
            "subjects": len({case["subject"] for case in plan["cases"]}),
        }
        summary["selection_coverage"] = _dr_selection_coverage(plan["cases"], case_coverage)
    if selection_groups is not None:
        summary["selection_groups"] = selection_groups
        summary["selection_design"] = {
            "policy": plan["selection"]["policy"],
            "population_size": plan["selection"]["population_size"],
            "sample_size": len(plan["cases"]),
            "seed": plan["selection"]["seed"],
            "category_order": plan["selection"]["category_order"],
            "category_counts": plan["selection"]["category_counts"],
            "difficulty_quotas": plan["selection"]["difficulty_quotas"],
            "difficulty_counts": plan["selection"]["difficulty_counts"],
            "eligible_candidates_by_category": plan["selection"]["eligible_candidates_by_category"],
            "population_by_source": plan["selection"]["population_by_source"],
            "sample_by_source": plan["selection"]["sample_by_source"],
            "population_by_language": plan["selection"]["population_by_language"],
            "sample_by_language": plan["selection"]["sample_by_language"],
            "population_by_source_language": plan["selection"]["population_by_source_language"],
            "sample_by_source_language": plan["selection"]["sample_by_source_language"],
            "population_by_layout": plan["selection"]["population_by_layout"],
            "sample_by_layout": plan["selection"]["sample_by_layout"],
            "representativeness": plan["selection"]["representativeness"],
        }
    summary["evaluator_diagnostics"] = {
        name: value for name, value in metrics.items() if name not in summary["metrics"]
    }
    timings = None
    if origin["kind"] == "acessilia":
        evidence = inference_evidence(destination, manifest)
        summary["system"] = inference_system(destination, evidence.get("system_sha256"))
        timings = evidence["cases"]
    summary["processing"] = processing_assessment(
        destination,
        plan,
        origin["kind"],
        rows=timings if (summary.get("system") or {}).get("engine") == "structure" else None,
        formula_page_stems=_formula_page_stems(artifacts),
    )
    if timings is not None:
        summary["runtime"] = quality_runtime(timings)
        add_remote_cache(summary, timings)
    worst = []
    observed = set()
    block_counts = {}
    for file in (artifacts / "result").glob("*_result.json"):
        if file.name.endswith("_metric_result.json"):
            continue
        records = read(file)
        if not isinstance(records, list):
            continue
        block_counts[file.stem] = len(records)
        for record in records:
            observed.add(Path(str(record.get("img_id", ""))).stem)
            values = record.get("metric") or {}
            errors = [
                float(values[key])
                for key in ("Edit_dist",)
                if isinstance(values.get(key), (int, float))
            ]
            for metric in ("TEDS", "CDM"):
                if isinstance(values.get(metric), (int, float)):
                    errors.append(1 - float(values[metric]))
            errors = [error for error in errors if math.isfinite(error)]
            if errors:
                worst.append(
                    {
                        "component": file.stem,
                        "id": record.get("img_id"),
                        "error": max(errors),
                        "gt": record.get("gt", ""),
                        "pred": record.get("pred", ""),
                    }
                )
    summary["worst_blocks"] = sorted(worst, key=lambda item: (-item["error"], str(item["id"])))[:10]
    expected = {Path(case["prediction"]).stem for case in plan["cases"]}
    summary["coverage"].update(
        scored_cases=len(expected & observed), unscored_cases=sorted(expected - observed)
    )
    summary["evaluated_blocks"] = block_counts
    summary = normalize_numbers(summary)
    label = (
        "AUTOVERIFICAÇÃO COM REFERÊNCIAS — NÃO É SCORE DO ACESSILIA"
        if plan["fixture"]
        else "Avaliação manual do Acessilia"
        if origin["kind"] == "acessilia"
        else "Avaliação de previsões importadas"
    )
    lines = [
        f"# {label}",
        "",
        f"Dataset: {plan['dataset']} @ {plan['dataset_revision']}",
        f"Avaliador: {plan['evaluator']['commit']}",
        f"Cobertura: {len(plan['cases'])} casos; {plan['unique_pages']} páginas únicas.",
        "Perfil basic: sem CDM e sem score Overall comparável ao ranking oficial."
        if profile == "basic"
        else (
            f"Perfil full: Overall local = {overall:.4f} (escala nominal 0–100)."
            if overall is not None
            else "Perfil full: Overall indisponível. " + aggregation["reason"]
        ),
        "",
        "## Métricas",
        "",
        "```json",
        json.dumps(summary["metrics"], indent=2, ensure_ascii=False),
        "```",
    ]
    if selection_groups is not None:
        lines += [
            "",
            "## Métricas por categoria de desafio",
            "",
            "A seleção reserva 16 páginas por categoria, com 4 fáceis, 6 médias e 6 difíceis. "
            "Cada página aparece uma única vez. Estas médias descrevem as páginas selecionadas; "
            "as cotas de desafio e os desvios de composição impedem interpretá-las como "
            "estimativas do conjunto completo. Os valores de TV em `selection_design` "
            "comparam as margens de origem, idioma e layout com o snapshot; não são pesos.",
            "",
            "```json",
            json.dumps(selection_groups, indent=2, ensure_ascii=False),
            "```",
        ]
    if "selection_coverage" in summary:
        coverage = summary["selection_coverage"]
        design = summary["selection_design"]
        lines += [
            "",
            "## Cobertura do DrDocBench-48",
            "",
            f"**{coverage['scored_cases']}/{coverage['planned_cases']} janelas pontuadas**. "
            f"{plan['unique_pages']} páginas únicas, {design['documents']} documentos e {design['subjects']} assuntos.",
            "",
            "Os grupos de continuidade usam a classificação da curadoria do manifesto. "
            "A cobertura conta janelas pontuadas pelas métricas do avaliador.",
            "",
            "| Critério | Grupo | Total | Pontuadas | Aplicáveis sem score | Sem métricas aplicáveis | Referência desconhecida |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in coverage["groups"])
        if coverage["not_applicable_case_ids"]:
            lines += ["", "Janelas sem métricas aplicáveis:", ""]
            lines.extend(f"- `{case_id}`" for case_id in coverage["not_applicable_case_ids"])
    lines[5:5] = [
        "",
        "## Diagnóstico do processamento",
        "",
        "Avisos são sinais para revisão, não uma classificação automática de falha. "
        "Ausência de avisos não comprova processamento completo: o Core pode não "
        "propagar todas as falhas. Em páginas com fórmula, a ausência de "
        "pddl_formula_diagnostics mantém o processamento como unknown. As métricas "
        "medem o arquivo produzido.",
        "",
        "```json",
        json.dumps(summary["processing"], indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    if overall is not None:
        lines += [
            "",
            "## Score Overall",
            "",
            f"**Overall: {overall:.4f}**",
            "",
            "Protocolo: `"
            + aggregation["protocol"]
            + "`. Resultado local; não é posição no ranking.",
            "",
            "```json",
            json.dumps(aggregation, indent=2, ensure_ascii=False),
            "```",
        ]
    if "runtime" in summary:
        lines += [
            "",
            "## Tempo de inferência",
            "",
            "Inclui startup do processo, cache e serviços; não mede GPU-hora.",
            "",
            "```json",
            json.dumps(summary["runtime"], indent=2),
            "```",
        ]
    lines += [
        "",
        f"Casos com pares pontuados: {summary['coverage']['scored_cases']}.",
        "Métricas nulas/vazias significam ausência de elementos ou resultado não finito, nunca score zero.",
    ]
    if summary["coverage"]["unscored_cases"]:
        lines += [
            "",
            "Casos sem pares pontuados: " + ", ".join(summary["coverage"]["unscored_cases"]),
        ]
    lines += [
        "",
        "## Blocos com maiores erros",
        "",
        "Triagem por métrica; severidade para o leitor exige revisão humana.",
    ]
    for block in summary["worst_blocks"]:
        lines += ["", f"### {block['id']} — {block['component']} — erro {block['error']:.4f}", ""]
        for case in plan["cases"]:
            if Path(case["prediction"]).stem == Path(str(block["id"])).stem:
                for number, image in enumerate(case["images"], 1):
                    link = quote(os.path.relpath(image, artifacts), safe="/")
                    lines.append(f"[Imagem {number}]({link})")
                break
        lines += ["", "Referência:", ""]
        lines += ["    " + line for line in str(block["gt"]).splitlines()]
        lines += ["", "Previsão:", ""] + ["    " + line for line in str(block["pred"]).splitlines()]
    lines += ["", "## Cobertura por componente", ""]
    lines += [
        "Casos aplicáveis vêm das anotações de referência. Casos sem pares, previsões "
        "vazias e componentes não aplicáveis permanecem distintos; uma avaliação que "
        "falha não produz este relatório. Valores nulos indicam ausência de score, não zero.",
        "",
        "| Componente / métrica | Aplicáveis | Pontuados | Sem score aplicável | Vazios | Cobertura |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for component, details in component_coverage.items():
        for metric, metric_details in details["metrics"].items():
            coverage_value = metric_details["coverage"]
            lines.append(
                f"| {component} / {metric} | {details['applicable_cases']} | "
                f"{metric_details['scored_applicable_cases']} | "
                f"{len(metric_details['unscored_applicable_cases'])} | "
                f"{details['empty_prediction_cases']} | "
                f"{coverage_value:.1%} |"
                if coverage_value is not None
                else f"| {component} / {metric} | {details['applicable_cases']} | "
                f"{metric_details['scored_applicable_cases']} | "
                f"{len(metric_details['unscored_applicable_cases'])} | "
                f"{details['empty_prediction_cases']} | indisponível |"
            )
    lines += ["", "## Resultados por caso", "", "```json"]
    lines += [
        json.dumps(
            {"coverage": case_coverage, "metrics": case_metrics}, indent=2, ensure_ascii=False
        )
    ]
    lines += ["```"]
    if document_metrics:
        lines += [
            "",
            "## Resultados por documento",
            "",
            "Média não ponderada dos casos com referência conhecida e componente aplicável. "
            "`metric_coverage` informa, por componente e métrica, os casos aplicáveis, "
            "os pontuados e a cobertura. O agrupamento exige `document_id` explícito.",
            "",
            "```json",
        ]
        lines += [json.dumps(document_metrics, indent=2, ensure_ascii=False), "```"]
    if evaluation_binding is not None:
        lines += ["", "## Vínculo da avaliação", "", "```json"]
        lines += [json.dumps(evaluation_binding, indent=2, ensure_ascii=False), "```"]
    (artifacts / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (artifacts / "report.html").write_text(render_evaluation_html(summary, plan), encoding="utf-8")
    write(artifacts / "summary.json", summary)


def _selection_group_summary(plan, case_metrics, case_coverage, component_coverage):
    selection = plan.get("selection")
    if selection is None or plan.get("dataset") == dr_selection.DATASET:
        return None

    case_groups = defaultdict(list)
    for case in plan["cases"]:
        group = case.get("selection_group")
        if not isinstance(group, dict) or group.get("category") not in selection["category_order"]:
            raise ValueError(f"Metadados do grupo de seleção ausentes: {case['id']}.")
        case_groups[group["category"]].append(case)

    output = {}
    for category in selection["category_order"]:
        cases = case_groups[category]
        document_groups = {
            case["selection_group"]["document_group"]
            for case in cases
            if case["selection_group"]["document_group"]
        }
        group_selection = [case["selection_group"] for case in cases]
        group = {
            "pages": len(cases),
            "eligible_candidates": selection["eligible_candidates_by_category"][category],
            "difficulty_bands": dict(Counter(item["difficulty_band"] for item in group_selection)),
            "sample_sources": dict(Counter(item["data_source"] for item in group_selection)),
            "sample_languages": dict(Counter(item["language"] for item in group_selection)),
            "sample_layouts": dict(Counter(item["layout"] for item in group_selection)),
            "inferred_document_groups": len(document_groups),
            "pages_without_inferred_document_group": sum(
                case["selection_group"]["document_group"] is None for case in cases
            ),
            "metrics": {},
        }
        for component, details in component_coverage.items():
            applicable = [
                case["id"]
                for case in cases
                if (case_coverage[case["id"]]["applicable"] or {}).get(component)
            ]
            for metric in details["metrics"]:
                scores = [
                    (case_id, case_metrics[case_id].get(component, {}).get(metric))
                    for case_id in applicable
                ]
                scored = [value for _, value in scores if value is not None]
                group["metrics"].setdefault(component, {})[metric] = {
                    "value": mean(scored) if scored else None,
                    "aggregation": "unweighted_mean_over_scored_pages",
                    "scale": "fraction −1–1" if metric == "TEDS" else "fraction 0–1",
                    "direction": "lower_is_better" if metric == "Edit_dist" else "higher_is_better",
                    "coverage": {
                        "expected_pages": len(cases),
                        "applicable_pages": len(applicable),
                        "scored_pages": len(scored),
                        "unscored_applicable_pages": [
                            case_id for case_id, value in scores if value is None
                        ],
                    },
                }
        output[category] = group
    return output


def _dr_selection_coverage(cases, case_coverage):
    states = {}
    for case in cases:
        case_id = case["id"]
        details = case_coverage[case_id]
        if details["applicable"] is None:
            state = "unknown_reference"
        elif not any(details["applicable"].values()):
            state = "not_applicable"
        elif any("scored" in metrics.values() for metrics in details["metrics"].values()):
            state = "scored"
        else:
            state = "applicable_unscored"
        states[case_id] = state

    groups = []
    dimensions = (
        (
            "Fase",
            "phase",
            {"subject_coverage": "Cobertura por assunto", "reinforcement": "Reforço"},
        ),
        ("Dificuldade", "difficulty_band", {"easy": "Fácil", "medium": "Média", "hard": "Difícil"}),
        (
            "Continuidade",
            "continuity_status",
            {
                "confirmed": "Confirmada",
                "related": "Elementos relacionados",
                "reviewed_no_continuation": "Contraste",
                "unverified": "Inconclusiva",
            },
        ),
    )
    for title, key, labels in dimensions:
        counters = defaultdict(Counter)
        for case in cases:
            counters[case["selection_group"][key]][states[case["id"]]] += 1
        for value, label in labels.items():
            count = counters[value]
            groups.append(
                (
                    title,
                    label,
                    sum(count.values()),
                    count["scored"],
                    count["applicable_unscored"],
                    count["not_applicable"],
                    count["unknown_reference"],
                )
            )
    totals = Counter(states.values())
    return {
        "planned_cases": len(cases),
        "scored_cases": totals["scored"],
        "applicable_unscored_cases": totals["applicable_unscored"],
        "not_applicable_cases": totals["not_applicable"],
        "unknown_reference_cases": totals["unknown_reference"],
        "not_applicable_case_ids": [
            case for case, state in states.items() if state == "not_applicable"
        ],
        "groups": groups,
    }


def normalize_numbers(value):
    """Keep JSON standard-compliant and distinguish non-applicable metrics from zero."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str) and value in {"NaN", "nan", "Infinity", "-Infinity"}:
        return None
    if isinstance(value, dict):
        return {key: normalize_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_numbers(item) for item in value]
    return value


def summarize_runtime(destination, plan):
    """Report measured attempts, including failed/partial inference, without GT scores."""
    from .io import digest, seal, verify_seal

    evidence_path = destination / "inference.json"
    if not evidence_path.is_file():
        raise ValueError("Tempos reais do Acessilia ausentes; execute predict.")
    verify_seal(evidence_path)
    evidence = read(evidence_path)
    if evidence.get("plan_sha256") != digest(destination / "plan.json"):
        raise ValueError("Evidência de inferência pertence a outro plano.")
    rows = evidence["cases"]
    timings = [
        json.loads(line) for line in (destination / "timings.jsonl").read_text().splitlines()
    ]
    if timings != rows:
        raise ValueError("Tempos divergentes da evidência de inferência selada.")
    expected = {case["id"]: len(case["images"]) for case in plan["cases"]}
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or not set(ids) <= expected.keys():
        raise ValueError("Casos de inferência inválidos.")
    if any(
        row["status"] not in {"ok", "failed", "timeout"}
        or not math.isfinite(row["seconds"])
        or row["seconds"] < 0
        or row["pages"] != expected[row["id"]]
        for row in rows
    ):
        raise ValueError("Medições de inferência inválidas.")
    seconds = sorted(row["seconds"] for row in rows)
    total = sum(seconds)
    successful = [row for row in rows if row["status"] == "ok"]
    attempted_pages = sum(row["pages"] for row in rows)
    successful_pages = sum(row["pages"] for row in successful)
    summary = {
        "dataset": plan["dataset"],
        "dataset_revision": plan["dataset_revision"],
        "profile": "runtime",
        "overall": None,
        "quality_metrics": None,
        "quality_reason": "Perfil de execução sem avaliação de referências.",
        "status": evidence["status"],
        "system": inference_system(destination, evidence.get("system_sha256")),
        "plan_sha256": digest(destination / "plan.json"),
        "inference_sha256": digest(evidence_path),
        "processing": processing_assessment(
            destination,
            plan,
            "acessilia",
            rows,
            formula_diagnostic_cases=runtime_formula_cases(destination, plan),
        ),
        "coverage": {
            "planned_cases": len(expected),
            "attempted_cases": len(rows),
            "unattempted_cases": len(expected) - len(rows),
            "unique_pages": plan["unique_pages"],
        },
        "runtime": {
            "inference_calls": sum(row.get("attempts", 1) for row in rows),
            "uncertain_calls": _uncertain_calls(rows),
            "failed_calls": sum(
                row.get("failed_attempts", int(row["status"] != "ok")) for row in rows
            ),
            "successful_cases": len(successful),
            "failures": len(rows) - len(successful),
            "timeouts": sum(row["status"] == "timeout" for row in rows),
            "success_rate": len(successful) / len(rows) if rows else None,
            "total_seconds": total,
            "mean_seconds_per_window": total / len(rows) if rows else None,
            "p50_seconds_per_window": seconds[math.ceil(len(rows) * 0.5) - 1] if rows else None,
            "p95_seconds_per_window": seconds[math.ceil(len(rows) * 0.95) - 1] if rows else None,
            "attempted_pages": attempted_pages,
            "successful_page_occurrences": successful_pages,
            "successful_pages_per_minute": successful_pages * 60 / total if total else None,
            "failures_by_kind": _failure_counts(rows),
        },
    }
    add_remote_cache(summary, rows)
    artifacts = destination / "runtime-report"
    write(artifacts / "summary.json", summary)
    (artifacts / "report.md").write_text(
        "# Execução do Acessilia\n\n"
        f"Dataset: {plan['dataset']} @ {plan['dataset_revision']}\n\n"
        "Sem métricas de qualidade ou Overall neste perfil.\n\n"
        "Diagnósticos de processamento estão incluídos abaixo; ausência de avisos "
        "não comprova processamento completo. Fórmulas sem diagnóstico do Core "
        "permanecem unknown. Sem referências para identificar fórmulas, a ausência "
        "desse diagnóstico também mantém o estado unknown.\n\n"
        "Tempos incluem startup do processo, preparação da entrada, cache e serviços; "
        "não medem apenas o modelo nem GPU-hora. Tempos e percentis acumulam todas "
        "as tentativas por caso, incluindo falhas, timeouts e retomadas. "
        "uncertain_calls indica tentativas que podem ter iniciado antes de uma interrupção. "
        "Elas entram em inference_calls e failed_calls como estimativas conservadoras. "
        "`failures_by_kind` classifica falhas por assinaturas conhecidas nos logs, sem expor o texto bruto; "
        "assinaturas não reconhecidas ficam como `process_failed`. "
        "Páginas na vazão contam ocorrências nas janelas; janelas vizinhas podem "
        "compartilhar páginas. Falhas consomem tempo, mas não contam na vazão de sucesso.\n\n"
        + "```json\n"
        + json.dumps(summary, indent=2, ensure_ascii=False)
        + "\n```\n",
        encoding="utf-8",
    )
    seal(artifacts / "summary.json")


def runtime_formula_cases(destination, plan):
    """Require diagnostics for formula or unlabelled cases, before evaluation exists."""
    references = plan.get("reference_sha256", {})
    if plan["dataset"] == olmocr.DATASET:
        formulas = set()
        for filename, expected in references.items():
            path = Path(filename)
            formulas.update(
                Path(row["pdf"]).with_suffix("").as_posix()
                for row in olmocr.read_tests(path, expected_sha256=expected)
                if row["type"] == "math"
            )
        return {
            case["id"] for case in plan["cases"] if case["id"] in formulas or not case["references"]
        }

    def pages(path):
        expected = references.get(str(path))
        if expected is None:
            return None
        if digest(path) != expected:
            raise ValueError(f"Referência alterada: {path}")
        data = read(path)
        return data if isinstance(data, list) else None

    omni_pages = (
        pages(destination / "ground-truth.json") if plan["dataset"] == "omnidocbench" else None
    )
    by_image = {
        Path(page.get("page_info", {}).get("image_path", "")).name: page
        for page in omni_pages or []
        if isinstance(page, dict)
    }
    required = set()
    for case in plan["cases"]:
        if plan["dataset"] == "omnidocbench":
            groups = [[by_image.get(Path(image).name)] for image in case["images"]]
        else:
            groups = [pages(Path(path)) for path in case.get("references", [])]
        if (
            len(groups) != len(case["images"])
            or not groups
            or any(group is None for group in groups)
        ):
            required.add(case["id"])
            continue
        for page in (page for group in groups for page in group):
            blocks = page.get("layout_dets") if isinstance(page, dict) else None
            if not isinstance(blocks, list) or any(
                not isinstance(block, dict) or block.get("category_type") == "equation_isolated"
                for block in blocks
            ):
                required.add(case["id"])
                break
    return required


def _formula_page_stems(artifacts):
    """Return page IDs with formula references in the official evaluator output."""
    files = list((artifacts / "result").glob("*_display_formula_result.json"))
    if len(files) != 1:
        return set()
    records = read(files[0])
    if not isinstance(records, list):
        return set()
    return {
        Path(str(row.get("img_id", ""))).stem
        for row in records
        if isinstance(row, dict) and str(row.get("gt", "")).strip()
    }


def _same_page_stem(case_stem, formula_stem):
    """Match evaluator page IDs to image stems even when a document prefix differs."""
    if not case_stem or not formula_stem:
        return False
    if case_stem == formula_stem:
        return True
    return any(
        longer.endswith(separator + shorter)
        for longer, shorter in ((case_stem, formula_stem), (formula_stem, case_stem))
        for separator in ("_", "-", "/")
    )


def _positive_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _failure_counts(rows):
    """Aggregate failed attempts, with conservative compatibility for older rows."""
    counts = {
        "benchmark_timeout": 0,
        "provider_timeout": 0,
        "provider_unavailable": 0,
        "process_failed": 0,
    }
    for row in rows:
        kinds = row.get("failure_kinds")
        if isinstance(kinds, dict):
            for kind, count in kinds.items():
                if kind in counts and isinstance(count, int) and not isinstance(count, bool):
                    counts[kind] += max(0, count)
            continue
        # Older evidence only distinguished outer benchmark timeouts.
        failed_attempts = row.get("failed_attempts", int(row.get("status") != "ok"))
        if not isinstance(failed_attempts, int) or isinstance(failed_attempts, bool):
            failed_attempts = int(row.get("status") != "ok")
        if row.get("status") == "timeout" and failed_attempts > 0:
            counts["benchmark_timeout"] += 1
            failed_attempts -= 1
        counts["process_failed"] += max(0, failed_attempts)
    return counts
