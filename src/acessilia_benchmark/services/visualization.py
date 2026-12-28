"""Create self-contained HTML views of quality reports and comparisons."""

import html
import json
from pathlib import Path


def _text(value):
    return html.escape(str(value), quote=True)


def _format(value):
    if value is None:
        return "Sem score"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _status(item, tolerance):
    gain = item.get("gain_points")
    if gain is None:
        return "Sem cobertura comparável"
    if gain < -tolerance:
        return "Regressão"
    if gain > tolerance:
        return "Melhora"
    return "Dentro da tolerância"


def _metric_rows(result, section):
    rows = []
    for key, item in sorted(result.get("metrics", {}).items()):
        if section == "global":
            include = not key.startswith(("case/", "document/", "selection_group/"))
        elif section == "selection_group":
            include = key.startswith("selection_group/")
        elif section == "document":
            include = key.startswith("document/")
        else:
            include = key.startswith("case/")
        if include:
            rows.append((key, item))
    return rows


def _metric_table(rows, tolerance):
    if not rows:
        return "<p>Nenhuma métrica neste grupo.</p>"
    body = []
    for key, item in rows:
        status = _status(item, tolerance)
        body.append(
            "<tr>"
            f'<th scope="row">{_text(key)}</th>'
            f"<td>{_text(_format(item.get('base')))}</td>"
            f"<td>{_text(_format(item.get('candidate')))}</td>"
            f"<td>{_text(_format(item.get('delta')))}</td>"
            f"<td>{_text(_format(item.get('gain_points')))}</td>"
            f'<td><span class="status">{_text(status)}</span></td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th scope="col">Métrica / unidade</th><th scope="col">Base</th>'
        '<th scope="col">Candidata</th><th scope="col">Delta</th>'
        '<th scope="col">Ganho (pontos)</th><th scope="col">Leitura</th>'
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _aggregate_chart(rows, tolerance):
    comparable = [(key, item) for key, item in rows if item.get("gain_points") is not None]
    if not comparable:
        return "<p>Não há deltas agregados finitos para desenhar.</p>"
    limit = max(1.0, max(abs(item["gain_points"]) for _, item in comparable))
    width = 880
    left = 330
    right = 250
    row_height = 34
    height = max(100, 54 + len(comparable) * row_height)
    center = left
    scale = min((left - 16), (right - 20)) / limit
    marks = []
    marks.append(f'<line x1="{center}" y1="18" x2="{center}" y2="{height - 10}" class="axis" />')
    for index, (key, item) in enumerate(comparable):
        y = 35 + index * row_height
        gain = item["gain_points"]
        length = abs(gain) * scale
        x = center - length if gain < 0 else center
        category = "regression" if gain < -tolerance else "gain" if gain > tolerance else "within"
        marks.append(
            f'<text x="8" y="{y + 4}" class="label">{_text(key)}</text>'
            f'<rect x="{x:.2f}" y="{y - 10}" width="{length:.2f}" height="18" '
            f'class="bar {category}" />'
            f'<text x="{center + right - 8}" y="{y + 4}" class="value">'
            f"{_text(f'{gain:+.2f} p.p.')} — {_text(_status(item, tolerance))}</text>"
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc">'
        '<title id="chart-title">Variação das métricas agregadas</title>'
        '<desc id="chart-desc">Barras à esquerda representam perda; barras à direita representam ganho. '
        "Os valores e estados também aparecem na tabela acessível abaixo.</desc>"
        + "".join(marks)
        + "</svg>"
    )


def _coverage_table(coverage):
    rows = []
    base = coverage.get("base", {})
    candidate = coverage.get("candidate", {})
    for component in sorted(base.keys() | candidate.keys()):
        base_details = base.get(component, {})
        candidate_details = candidate.get(component, {})
        base_metrics = base_details.get("metrics", {})
        candidate_metrics = candidate_details.get("metrics", {})
        for metric in sorted(base_metrics.keys() | candidate_metrics.keys()):
            before = base_metrics.get(metric, {})
            after = candidate_metrics.get(metric, {})
            before_fraction = before.get("coverage")
            after_fraction = after.get("coverage")
            before_label = "indisponível" if before_fraction is None else f"{before_fraction:.1%}"
            after_label = "indisponível" if after_fraction is None else f"{after_fraction:.1%}"
            rows.append(
                "<tr>"
                f'<th scope="row">{_text(component)} / {_text(metric)}</th>'
                f"<td>{_text(base_details.get('applicable_cases', 0))} / "
                f"{_text(candidate_details.get('applicable_cases', 0))}</td>"
                f"<td>{_text(before.get('scored_applicable_cases', 0))} / "
                f"{_text(after.get('scored_applicable_cases', 0))}</td>"
                f"<td>{_text(len(before.get('unscored_applicable_cases', [])))} / "
                f"{_text(len(after.get('unscored_applicable_cases', [])))}</td>"
                f"<td>{_text(base_details.get('empty_prediction_cases', 0))} / "
                f"{_text(candidate_details.get('empty_prediction_cases', 0))}</td>"
                f"<td>{_text(before_label)} / {_text(after_label)}</td>"
                "</tr>"
            )
    if not rows:
        return "<p>Cobertura por componente não disponível.</p>"
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th scope="col">Componente / métrica</th><th scope="col">Aplicáveis B/C</th>'
        '<th scope="col">Pontuados B/C</th><th scope="col">Sem score B/C</th>'
        '<th scope="col">Previsões vazias B/C</th><th scope="col">Cobertura B/C</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _document_coverage_table(document_metrics):
    base = document_metrics.get("base", {})
    candidate = document_metrics.get("candidate", {})
    rows = []
    for document_id in sorted(base.keys() | candidate.keys()):
        base_details = base.get(document_id, {})
        candidate_details = candidate.get(document_id, {})
        base_coverage = base_details.get("metric_coverage", {})
        candidate_coverage = candidate_details.get("metric_coverage", {})
        for component in sorted(base_coverage.keys() | candidate_coverage.keys()):
            base_metrics = base_coverage.get(component, {})
            candidate_metrics = candidate_coverage.get(component, {})
            for metric in sorted(base_metrics.keys() | candidate_metrics.keys()):
                before = base_metrics.get(metric, {})
                after = candidate_metrics.get(metric, {})
                before_fraction = before.get("coverage")
                after_fraction = after.get("coverage")
                before_label = (
                    "indisponível" if before_fraction is None else f"{before_fraction:.1%}"
                )
                after_label = "indisponível" if after_fraction is None else f"{after_fraction:.1%}"
                rows.append(
                    "<tr>"
                    f'<th scope="row">{_text(document_id)} / {_text(component)} / '
                    f"{_text(metric)}</th>"
                    f"<td>{_text(base_details.get('case_count', 0))} / "
                    f"{_text(candidate_details.get('case_count', 0))}</td>"
                    f"<td>{_text(before.get('applicable_cases', 0))} / "
                    f"{_text(after.get('applicable_cases', 0))}</td>"
                    f"<td>{_text(before.get('scored_applicable_cases', 0))} / "
                    f"{_text(after.get('scored_applicable_cases', 0))}</td>"
                    f"<td>{_text(before_label)} / {_text(after_label)}</td>"
                    "</tr>"
                )
    if not rows:
        return "<p>Cobertura documental não disponível.</p>"
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th scope="col">Documento / componente / métrica</th>'
        '<th scope="col">Casos no plano B/C</th>'
        '<th scope="col">Aplicáveis B/C</th><th scope="col">Pontuados B/C</th>'
        '<th scope="col">Cobertura B/C</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _case_status_table(coverage):
    base = coverage.get("base", {})
    candidate = coverage.get("candidate", {})
    if not base and not candidate:
        return "<p>Estado por caso não disponível.</p>"
    rows = []
    for case_id in sorted(base.keys() | candidate.keys()):
        base_details = base.get(case_id, {})
        candidate_details = candidate.get(case_id, {})
        applicability = base_details.get("applicable") or candidate_details.get("applicable") or {}
        rows.append(
            "<tr>"
            f'<th scope="row">{_text(case_id)}</th>'
            f"<td>{_text(base_details.get('prediction', 'unknown'))}</td>"
            f"<td>{_text(candidate_details.get('prediction', 'unknown'))}</td>"
            f"<td>{_text(base_details.get('reference', candidate_details.get('reference', 'unknown')))}</td>"
            f"<td>{_text(', '.join(name for name, yes in applicability.items() if yes) or 'nenhum/indisponível')}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th scope="col">Caso</th><th scope="col">Previsão base</th>'
        '<th scope="col">Previsão candidata</th>'
        '<th scope="col">Referência</th><th scope="col">Componentes aplicáveis</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _case_highlight_table(highlights):
    if not highlights:
        return "<p>Não há destaque por caso.</p>"
    rows = []
    for kind, label in (
        ("largest_regressions", "Maiores regressões"),
        ("largest_improvements", "Maiores melhoras"),
    ):
        for item in highlights.get(kind, []):
            rows.append(
                "<tr>"
                f'<th scope="row">{_text(item.get("case_id"))}</th>'
                f"<td>{_text(label)}</td>"
                f"<td>{item.get('mean_gain_points', 0):+.2f}</td>"
                f"<td>{_text(len(item.get('metrics', {})))}</td>"
                "</tr>"
            )
    if not rows:
        return "<p>Nenhum caso teve ganho médio positivo ou negativo.</p>"
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th scope="col">Caso</th><th scope="col">Estado</th>'
        '<th scope="col">Ganho médio (pontos)</th><th scope="col">Métricas usadas</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _pre(value):
    return "<pre>" + _text(json.dumps(value, indent=2, ensure_ascii=False)) + "</pre>"


def _table(headers, rows):
    if not rows:
        return "<p>Nenhum resultado disponível.</p>"
    header = "".join(f'<th scope="col">{_text(label)}</th>' for label in headers)
    body = "".join(
        f'<tr><th scope="row">{_text(label)}</th>'
        + "".join(f"<td>{value}</td>" for value in values)
        + "</tr>"
        for label, *values in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _score_rows(tree, prefix=""):
    for name, value in sorted(tree.items()):
        path = f"{prefix} / {name}" if prefix else name
        if isinstance(value, dict):
            yield from _score_rows(value, path)
        else:
            yield path, value


def _score_meter(value, maximum):
    label = _text(_format(value))
    if not isinstance(value, (int, float)) or not 0 <= value <= maximum:
        return label
    return f'<meter aria-label="Score {label} de {maximum}" value="{value}" max="{maximum}"></meter> {label}'


def render_evaluation_html(summary, plan):
    heading = f"Avaliação de {plan['dataset']}"
    global_rows = [(key, _score_meter(value, 1)) for key, value in _score_rows(summary["metrics"])]
    global_rows.insert(0, ("Overall local (0–100 nominal)", _score_meter(summary["overall"], 100)))
    cases = summary["case_coverage"]
    scores = summary["case_metrics"]
    rankings = {}
    case_rows = []
    status_rows = []
    selection_coverage = summary.get("selection_coverage")
    ordered_cases = (
        [(case["id"], cases[case["id"]]) for case in plan["cases"]]
        if selection_coverage
        else sorted(cases.items())
    )
    for case_id, details in ordered_cases:
        status_rows.append((case_id, _text(details["prediction"]), _text(details["reference"])))
        for component, metrics in sorted(details["metrics"].items()):
            for metric, status in sorted(metrics.items()):
                value = scores[case_id].get(component, {}).get(metric)
                case_rows.append(
                    (
                        case_id,
                        _text(f"{component} / {metric}"),
                        _text(status),
                        _text(_format(value)),
                    )
                )
                if status == "scored" and (details["applicable"] or {}).get(component):
                    rankings.setdefault((component, metric), []).append((value, case_id))
    extremes = []
    for (component, metric), ranked in sorted(rankings.items()):
        ordered = sorted(
            ranked, key=lambda row: (row[0] if metric == "Edit_dist" else -row[0], row[1])
        )
        best, worst = ordered[0], ordered[-1]
        extremes.append(
            (
                f"{component} / {metric}",
                _text(f"{best[1]} ({_format(best[0])})"),
                _text(f"{worst[1]} ({_format(worst[0])})"),
                str(len(ranked)),
            )
        )
    document_rows = []
    for document_id, details in sorted(summary.get("document_metrics", {}).items()):
        for component, metrics in sorted(details["metrics"].items()):
            for metric, value in sorted(metrics.items()):
                coverage = details["metric_coverage"][component][metric]
                document_rows.append(
                    (
                        document_id,
                        _text(f"{component} / {metric}"),
                        _text(_format(value)),
                        f"{coverage['scored_applicable_cases']} / {coverage['applicable_cases']}",
                    )
                )
    component_rows = [
        (
            f"{component} / {metric}",
            str(data["scored_applicable_cases"]),
            str(details["applicable_cases"]),
        )
        for component, details in sorted(summary["component_coverage"].items())
        for metric, data in sorted(details["metrics"].items())
    ]
    origin = summary["prediction_origin"].get("kind")
    origin_label = "Autoverificação com referências" if summary["fixture"] else origin
    selection_html = ""
    if selection_coverage:
        design = summary["selection_design"]
        group_table = _table(
            (
                "Critério",
                "Grupo",
                "Total",
                "Pontuadas",
                "Aplicáveis sem score",
                "Sem métricas aplicáveis",
                "Referência desconhecida",
            ),
            selection_coverage["groups"],
        )
        excluded = selection_coverage["not_applicable_case_ids"]
        excluded_list = (
            "<p>Janelas sem métricas aplicáveis</p><ul>"
            + "".join(f"<li>{_text(case_id)}</li>" for case_id in excluded)
            + "</ul>"
            if excluded
            else ""
        )
        selection_html = f"""<h2>Cobertura do DrDocBench-48</h2>
<p><strong>{selection_coverage["scored_cases"]}/{selection_coverage["planned_cases"]} janelas pontuadas</strong>.
{plan["unique_pages"]} páginas únicas, {design["documents"]} documentos e {design["subjects"]} assuntos.</p>
<p>Os grupos de continuidade vêm da curadoria do manifesto.</p>
{group_table}{excluded_list}"""
    body = f"""<h1>{_text(heading)}</h1>
<p>Revisão {_text(plan["dataset_revision"])}. Perfil {_text(summary["profile"])}. Origem {_text(origin_label)}.</p>
<p>{len(cases)} casos. {sum(case["prediction"] == "empty" for case in cases.values())} previsões vazias.</p>
{selection_html}
<h2>Resultados agregados</h2>
<p>Menor Edit distance indica melhor resultado. Para TEDS, CDM e Overall, maior é melhor.</p>
{_table(("Métrica", "Score"), global_rows)}
<h2>Cobertura por componente</h2>
{_table(("Métrica", "Casos pontuados", "Casos aplicáveis"), component_rows)}
<h2>Melhores e piores casos por métrica</h2>
{_table(("Métrica", "Melhor", "Pior", "Casos pontuados"), extremes)}
<h2>Resultados por documento</h2>
{_table(("Documento", "Métrica", "Score", "Pontuados / aplicáveis"), document_rows)}
<h2>Previsões e referências</h2>
{_table(("Caso", "Previsão", "Referência"), status_rows)}
<h2>Resultados por caso</h2>
{_table(("Caso", "Métrica", "Estado", "Score"), case_rows)}
"""
    return _page(heading, body)


def olmocr_processing_lines(summary):
    processing = summary["processing"]
    yield f"Estado: {processing['status']}"
    cache = summary.get("runtime", {}).get("remote_cache")
    if cache:
        yield (
            f"Cache remoto de structure: hits={cache['hits']}, misses={cache['misses']}, "
            f"tentativas desconhecidas={cache['unknown']}, "
            f"uso solicitado={cache['requested_use_remote_cache']}, "
            f"políticas mistas={cache['mixed_policy']}"
        )
    for case in processing["cases"]:
        messages = [*(case.get("warnings") or []), *case.get("signals", [])]
        if messages or case["status"] == "unknown":
            yield f"{case['id']}: " + " · ".join(messages or [case["status"]])


def render_olmocr_html(summary, plan, title):
    origin = summary["prediction_origin"]
    rows = [
        (group, row["passed"], row["tests"], _score_meter(row["passed"] / row["tests"], 1))
        for group, row in sorted(summary["by_group"].items())
    ]
    details = (
        '<a href="failed-tests.jsonl">Testes que falharam</a>'
        if any(row["passed"] < row["tests"] for row in summary["by_group"].values())
        else ""
    )
    body = f"""<h1>{_text(title)}</h1>
<p>{len(plan["cases"])} PDFs · revisão {_text(plan["dataset_revision"])} ·
perfil {_text(summary["profile"])} · previsões {_text(origin.get("label", origin["kind"]))}</p>
<h2>Score oficial da Ai2</h2>
<p>{summary["overall"]:.1f}% · média das taxas de aprovação por grupo</p>
{_table(("Grupo", "Aprovados", "Total", "Taxa"), rows)}
<h2>Processamento e cache</h2>
<ul>{"".join(f"<li>{_text(line)}</li>" for line in olmocr_processing_lines(summary))}</ul>
<p><a href="evaluator.log">Saída do avaliador oficial</a> {details}</p>"""
    return _page(title, body)


def render_comparison_html(result):
    """Render aggregate, group, document, case and provenance details offline."""
    globals_ = _metric_rows(result, "global")
    tolerance = result.get("tolerance", 0)
    verdict = result.get("verdict", "indisponível")
    runtime = result.get("runtime_deltas", {})
    runtime_section = (
        "<h2>Variações de execução</h2>"
        + "".join(
            f"<p><strong>{label}</strong> {_text(result['cache_warnings'][side])}</p>"
            for side, label in (("base", "Base"), ("candidate", "Candidata"))
            if side in result.get("cache_warnings", {})
        )
        + _pre(runtime)
        + "<p>Tempo e falhas são relatados separadamente das métricas de qualidade.</p>"
        if result.get("profile") == "runtime" or result.get("cache_warnings")
        else ""
    )
    global_chart = _aggregate_chart(globals_, tolerance)
    global_table = _metric_table(globals_, tolerance)
    coverage_table = _coverage_table(result.get("component_coverage", {}))
    case_status_table = _case_status_table(result.get("case_coverage", {}))
    group_table = _metric_table(_metric_rows(result, "selection_group"), tolerance)
    document_table = _metric_table(_metric_rows(result, "document"), tolerance)
    document_coverage_table = _document_coverage_table(result.get("document_metrics", {}))
    case_table = _metric_table(_metric_rows(result, "case"), tolerance)
    case_highlights = _case_highlight_table(result.get("case_highlights", {}))
    provenance = {
        "selection": result.get("selection"),
        "systems": result.get("systems"),
        "prediction_origins": result.get("prediction_origins"),
        "evaluator_runtime": result.get("evaluator_runtime"),
        "evaluation_bindings": result.get("evaluation_bindings"),
    }
    heading = f"Comparação {result.get('base')} × {result.get('candidate')}"
    body = f"""<h1>{_text(heading)}</h1>
<p>Veredito: <strong>{_text(verdict)}</strong>. Perfil: {_text(result.get("profile"))}.</p>
<p>{_text(result.get("scope"))}</p>
<section class="summary" aria-labelledby="context-title">
<h2 id="context-title">Contexto e protocolo</h2>
<dl>
<dt>Dataset e revisão</dt><dd>{_text(result.get("dataset"))} @ {_text(result.get("dataset_revision"))}</dd>
<dt>Unidade</dt><dd>{_text(result.get("unit"))}; janela {_text(result.get("window_size"))}</dd>
<dt>Avaliador</dt><dd>{_text((result.get("evaluator") or {}).get("commit", "não informado"))}</dd>
<dt>Protocolo Overall</dt><dd>{_text(result.get("protocol") or "sem Overall neste perfil")}</dd>
<dt>Limite de regressão</dt><dd>{_text(tolerance)} pontos na escala 0–100</dd>
<dt>Revisão de processamento</dt><dd>{"Sim" if result.get("processing_review") else "Não reportada"}</dd>
</dl>
</section>
<section aria-labelledby="aggregate-title">
<h2 id="aggregate-title">Métricas agregadas</h2>
{global_chart}
{global_table}
</section>
<section aria-labelledby="coverage-title">
<h2 id="coverage-title">Denominadores e cobertura</h2>
{coverage_table}
<h3>Estado por caso</h3>
{case_status_table}
</section>
<section aria-labelledby="group-title">
<h2 id="group-title">Métricas por grupo de seleção</h2>
{group_table}
</section>
<section aria-labelledby="document-title">
<h2 id="document-title">Métricas por documento com ID explícito</h2>
{document_table}
<h3>Cobertura documental por métrica</h3>
{document_coverage_table}
</section>
<section aria-labelledby="case-title">
<h2 id="case-title">Métricas por caso</h2>
{case_table}
<h3>Maiores melhoras e regressões</h3>
{case_highlights}
<p>O destaque usa a média não ponderada dos ganhos finitos das métricas disponíveis por caso.</p>
</section>
{runtime_section}
<details><summary>Proveniência, sistemas e origem das previsões</summary>
{_pre(provenance)}
</details>
"""
    return _page(heading, body)


def _page(title, body):
    return f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_text(title)}</title>
<style>
:root {{ color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif; }}
body {{ max-width: 1120px; margin: 2rem auto; padding: 0 1rem; }}
h1, h2 {{ line-height: 1.2; }}
.summary {{ border: 1px solid; border-radius: .5rem; padding: 1rem; margin: 1rem 0; }}
.table-wrap {{ overflow-x: auto; margin: 1rem 0 2rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #777; padding: .5rem .65rem; text-align: left; vertical-align: top; }}
thead {{ background: color-mix(in srgb, CanvasText 12%, Canvas); }}
.status {{ font-weight: 650; }}
svg {{ width: 100%; height: auto; margin: 1rem 0; }}
.axis {{ stroke: currentColor; stroke-width: 1; }}
.bar {{ fill: #386cb0; }} .bar.regression {{ fill: #a52a2a; }}
.bar.within {{ fill: #777; }} .label, .value {{ fill: currentColor; font-size: 12px; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid #777; padding: .8rem; }}
@media (prefers-reduced-motion: reduce) {{ * {{ scroll-behavior: auto !important; }} }}
</style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""


def write_comparison_html(path: Path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(render_comparison_html(result))
