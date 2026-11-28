"""Create a self-contained, accessible HTML view of a comparison result."""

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
    width = 720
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
            f'<rect x="{x:.2f}" y="{y - 10}" width="{max(1, length):.2f}" height="18" '
            f'class="bar {category}" />'
            f'<text x="{center + right - 8}" y="{y + 4}" class="value">'
            f"{_text(f'{gain:+.2f} p.p.')} — {_text(_status(item, tolerance))}</text>"
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc">'
        '<title id="chart-title">Variação das métricas agregadas</title>'
        '<desc id="chart-desc">Barras à esquerda representam regressão; barras à direita representam melhora. '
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


def render_comparison_html(result):
    """Render aggregate, group, document, case and provenance details offline."""
    globals_ = _metric_rows(result, "global")
    tolerance = result.get("tolerance", 0)
    verdict = result.get("verdict", "indisponível")
    runtime = result.get("runtime_deltas", {})
    runtime_section = (
        "<h2>Variações de execução</h2>"
        + _pre(runtime)
        + "<p>Tempo e falhas são relatados separadamente das métricas de qualidade.</p>"
        if result.get("profile") == "runtime"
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
    }
    return f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Comparação {_text(result.get("base"))} × {_text(result.get("candidate"))}</title>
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
.bar.within {{ fill: #777; }} .label {{ font-size: 12px; }} .value {{ font-size: 12px; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid #777; padding: .8rem; }}
@media (prefers-reduced-motion: reduce) {{ * {{ scroll-behavior: auto !important; }} }}
</style>
</head>
<body>
<main>
<h1>Comparação: {_text(result.get("base"))} × {_text(result.get("candidate"))}</h1>
<p>Veredito: <strong>{_text(verdict)}</strong>. Profile: {_text(result.get("profile"))}.</p>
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
<p>O agrupamento por documento só é emitido quando o plano contém um identificador explícito.</p>
</section>
<section aria-labelledby="case-title">
<h2 id="case-title">Métricas por caso</h2>
{case_table}
<h3>Maiores melhoras e regressões</h3>
{case_highlights}
<p>O destaque usa a média não ponderada dos ganhos finitos das métricas disponíveis por caso; não é um score oficial.</p>
</section>
{runtime_section}
<details><summary>Proveniência, sistemas e origem das previsões</summary>
{_pre(provenance)}
</details>
<p>Relatório autocontido. Não carrega JavaScript, CSS, fontes ou dados de rede.</p>
</main>
</body>
</html>
"""


def write_comparison_html(path: Path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_comparison_html(result), encoding="utf-8")
