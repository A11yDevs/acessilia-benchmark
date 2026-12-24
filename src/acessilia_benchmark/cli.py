"""Command-line entrypoints for reproducible benchmark runs."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from .core.catalog import download, load_registry, verify
from .core.runs import import_predictions, prepare
from .core.workspace import Workspace
from .io import write
from .services.comparison import compare
from .services.doctor import diagnose
from .services.evaluation import evaluate
from .services.inference import predict
from .services.pipeline import run_dataset
from .services.render_tools import install as install_render_tools
from .services.runtime import setup
from .services.selfcheck import smoke
from .services.submission import submit


def main():
    workspace = Workspace.discover()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    sub = commands.add_parser("run", help="Baixar, preparar, executar e gerar métricas.")
    sub.add_argument("dataset", choices=load_registry(workspace))
    sub.add_argument("--run", help="Nome opcional; por padrão gera um identificador único.")
    sub.add_argument(
        "--acessilia-repo",
        type=Path,
        default=os.environ.get("ACESSILIA_REPO"),
        help="Checkout do Core; também aceita ACESSILIA_REPO.",
    )
    sub.add_argument("--python", type=Path, default=os.environ.get("ACESSILIA_PYTHON"))
    sub.add_argument("--data-dir", type=Path, default=workspace.data)
    sub.add_argument("--limit", type=int, default=0, help="Casos; padrão: todo o dataset (0).")
    sub.add_argument("--seed", type=int, default=42)
    sub.add_argument(
        "--selection-file",
        type=Path,
        help="Manifesto fixo OmniDocBench-80, agrupado por desafio e dificuldade.",
    )
    sub.add_argument("--profile", choices=["auto", "basic", "full", "runtime"], default="auto")
    sub.add_argument("--timeout", type=float, default=1800, help="Segundos por caso.")
    sub.add_argument("--evaluation-timeout", type=float, default=1800)
    sub.add_argument("--skip-setup", action="store_true", help="Reutilizar ambientes preparados.")
    sub.add_argument(
        "--offline", action="store_true", help="Não baixar dados nem preparar ambientes."
    )
    sub.add_argument("--window-size", type=int, choices=[1, 2], default=2)
    sub.add_argument("--engine", choices=["pipeline", "structure"], default="pipeline")
    sub.add_argument("--provider", help="Provider da Toolbox; requer engine structure.")
    sub = commands.add_parser("setup")
    sub.add_argument("dataset", choices=load_registry(workspace), nargs="?")
    sub = commands.add_parser(
        "setup-render-tools", help="Instalar ferramentas locais de renderização."
    )
    sub.add_argument("dataset", choices=("omnidocbench", "drdocbench-dev"), nargs="?")
    for action in ("prepare", "smoke"):
        sub = commands.add_parser(action)
        sub.add_argument("dataset", choices=load_registry(workspace))
        sub.add_argument("--run", required=True)
        sub.add_argument("--data-dir", type=Path, default=workspace.root / "data")
        sub.add_argument("--window-size", type=int, choices=[1, 2], default=2)
        if action == "prepare":
            sub.add_argument(
                "--limit", type=int, default=0, help="Número de casos; padrão: todo o dataset (0)."
            )
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument(
                "--selection-file",
                type=Path,
                help="Manifesto fixo OmniDocBench-80, agrupado por desafio e dificuldade.",
            )
    sub = commands.add_parser("predict")
    sub.add_argument("--run", required=True)
    sub.add_argument("--acessilia-repo", type=Path, required=True)
    sub.add_argument(
        "--python",
        type=Path,
        help="Interpretador do Acessilia; detecta .venv ou Poetry por padrão.",
    )
    sub.add_argument("--timeout", type=float, default=1800)
    sub.add_argument("--engine", choices=["pipeline", "structure"], default="pipeline")
    sub.add_argument("--provider")
    sub.add_argument("--resume", action="store_true", help="Retomar falhas/casos pendentes.")
    sub = commands.add_parser("submit", help="Gerar zip Dr.DocBench test completo; sem envio.")
    sub.add_argument("--run", required=True)
    sub = commands.add_parser("compare", help="Comparar rodadas avaliadas na mesma amostra.")
    sub.add_argument("base")
    sub.add_argument("candidate")
    sub.add_argument("--profile", choices=["basic", "full", "runtime"], default="full")
    sub.add_argument("--tolerance", type=float, default=0, help="Tolerância em pontos de 0–100.")
    sub.add_argument("--output", type=Path)
    sub.add_argument(
        "--html-output", type=Path, help="Exportar relatório HTML offline e acessível."
    )
    sub.add_argument("--fail-on-regression", action="store_true")
    sub.add_argument(
        "--fail-on-processing-review",
        action="store_true",
        help="Retornar código 1 se o processamento exigir revisão manual.",
    )
    sub = commands.add_parser("evaluate")
    sub.add_argument("--run", required=True)
    sub.add_argument("--profile", choices=["auto", "basic", "full", "runtime"], default="auto")
    sub.add_argument("--timeout", type=float, default=1800)
    sub = commands.add_parser("doctor")
    sub.add_argument(
        "--dataset",
        choices=load_registry(workspace),
        help="Verificar apenas o avaliador deste dataset após setup seletivo.",
    )
    sub.add_argument("--acessilia-repo", type=Path)
    sub.add_argument("--python", type=Path)
    sub.add_argument(
        "--toolbox-url",
        help="Sobrescrever a URL Toolbox do Core (ou TOOLBOX_BASE_URL sem --acessilia-repo).",
    )
    sub.add_argument("--output", type=Path)
    sub = commands.add_parser("import-predictions")
    sub.add_argument("--run", required=True)
    sub.add_argument("--source", type=Path, required=True)
    sub.add_argument("--label", required=True)
    args = parser.parse_args()
    try:
        if args.action == "run":
            if args.acessilia_repo is None:
                raise ValueError("Informe --acessilia-repo ou defina ACESSILIA_REPO.")
            run_dataset(
                workspace,
                args.dataset,
                args.acessilia_repo,
                name=args.run,
                python=args.python,
                data_dir=args.data_dir,
                limit=args.limit,
                seed=args.seed,
                profile=args.profile,
                timeout=args.timeout,
                evaluation_timeout=args.evaluation_timeout,
                skip_setup=args.skip_setup,
                offline=args.offline,
                window_size=args.window_size,
                engine=args.engine,
                provider=args.provider,
                selection_file=args.selection_file,
            )
        elif args.action == "submit":
            submit(workspace, args.run)
        elif args.action == "compare":
            result = compare(
                workspace,
                args.base,
                args.candidate,
                args.profile,
                args.tolerance,
                args.output,
                args.html_output,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if args.fail_on_regression and result["quality_regressions"]:
                parser.exit(1)
            if args.fail_on_processing_review and result["processing_review"]:
                parser.exit(1)
        elif args.action == "doctor":
            result = diagnose(
                workspace, args.acessilia_repo, args.python, args.toolbox_url, args.dataset
            )
            if args.output:
                write(args.output, result)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if not result["ready_for_evaluation"] or (
                args.acessilia_repo and not result["ready_for_inference"]
            ):
                parser.exit(1)
        elif args.action == "import-predictions":
            import_predictions(workspace, args.run, args.source, args.label)
        elif args.action == "setup-render-tools":
            install_render_tools(workspace, args.dataset)
        elif args.action == "setup":
            setup(workspace, args.dataset)
        elif args.action == "prepare":
            if args.limit < 0:
                raise ValueError("--limit deve ser >= 0.")
            prepare(
                workspace,
                args.dataset,
                args.run,
                args.data_dir.resolve(),
                args.limit,
                args.seed,
                window_size=args.window_size,
                selection_file=args.selection_file,
            )
        elif args.action == "smoke":
            smoke(
                workspace,
                args.dataset,
                args.run,
                args.data_dir.resolve(),
                window_size=args.window_size,
            )
        elif args.action == "predict":
            if args.timeout <= 0:
                raise ValueError("--timeout deve ser positivo.")
            predict(
                workspace,
                args.run,
                args.acessilia_repo,
                args.python,
                args.timeout,
                engine=args.engine,
                provider=args.provider,
                resume=args.resume,
            )
        elif args.action == "evaluate":
            evaluate(workspace, args.run, args.profile, timeout=args.timeout)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Erro: {error}\n")


def datasets_main():
    workspace = Workspace.discover()
    registry = load_registry(workspace)
    parser = argparse.ArgumentParser(description="Obter/verificar datasets com revisões fixadas.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    for action in ("download", "verify"):
        sub = commands.add_parser(action)
        sub.add_argument("dataset", choices=registry)
        sub.add_argument("--data-dir", type=Path, default=workspace.data)
    args = parser.parse_args()
    try:
        if args.action == "list":
            for name, spec in registry.items():
                print(f"{name}: {spec['repo_id']} @ {spec['revision']} ({spec['split']})")
        else:
            action = download if args.action == "download" else verify
            action(args.dataset, registry[args.dataset], args.data_dir.expanduser().resolve())
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Erro: {error}\n")
