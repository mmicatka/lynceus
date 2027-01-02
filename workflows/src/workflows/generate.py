# workflows/src/workflows/generate_workflow.py


from pathlib import Path

import click
import yaml
from pydantic import ValidationError

from workflows.config.common import ConfigError
from workflows.config.core import WorkflowConfigs
from workflows.registry import WORKFLOW_REGISTRY

CONFIG_ERRORS = (ConfigError, ValidationError, yaml.YAMLError)


def _infer_configs_dir(screen_path: Path) -> Path:
    resolved = screen_path.resolve()
    if resolved.parent.name == "screens":
        return resolved.parent.parent
    return Path("configs")


def _load_configs(
    screen_path: Path,
    templates_path: Path,
    configs_dir: Path | None = None,
    priority: int | None = None,
    pod_priority_class_name: str | None = None,
) -> WorkflowConfigs:
    root = configs_dir or _infer_configs_dir(screen_path)
    try:
        return WorkflowConfigs.load(
            configs_dir=root,
            screen_path=screen_path,
            templates_path=templates_path,
            priority=priority,
            pod_priority_class_name=pod_priority_class_name,
        )
    except CONFIG_ERRORS as error:
        raise click.ClickException(str(error)) from error


def _render_workflows(
    names: tuple[str, ...],
    configs: WorkflowConfigs,
) -> dict[str, str]:
    rendered: dict[str, str] = {}
    for name in names:
        click.echo(f"Building workflow: {name}...")
        rendered[name] = WORKFLOW_REGISTRY[name](configs).to_yaml()
    return rendered


def _write_workflows(
    rendered: dict[str, str],
    out_dir: Path,
    config_suffix: str,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in rendered.items():
        path = out_dir / f"{name}_{config_suffix}.yaml"
        path.write_text(content)
        paths.append(path)
    return paths


@click.command()
@click.option(
    "-w",
    "--workflow",
    "workflows",
    multiple=True,
    required=True,
    type=click.Choice(list(WORKFLOW_REGISTRY)),
    help="Name of the workflow to generate. Can be passed multiple times.",
)
@click.option(
    "-o",
    "--out-dir",
    default=".",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to save the generated YAML files. Created if missing.",
)
@click.option(
    "-s",
    "--screen-config",
    "screen_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Screen manifest YAML defining candidates, targets, and filter slugs.",
)
@click.option(
    "--configs-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Root configs directory (inferred from screen path if under screens/).",
)
@click.option(
    "-t",
    "--templates-config",
    "templates_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Templates YAML defining how and where each template runs.",
)
@click.option(
    "--priority",
    type=int,
    default=None,
    help="Argo controller queue priority (higher values run first).",
)
@click.option(
    "--pod-priority-class",
    "pod_priority_class_name",
    type=str,
    default=None,
    help="Pod priority class name for workflow pods.",
)
def generate(
    workflows: tuple[str, ...],
    out_dir: Path,
    screen_path: Path,
    configs_dir: Path | None,
    templates_path: Path,
    priority: int | None,
    pod_priority_class_name: str | None,
) -> None:
    configs = _load_configs(
        screen_path=screen_path,
        templates_path=templates_path,
        configs_dir=configs_dir,
        priority=priority,
        pod_priority_class_name=pod_priority_class_name,
    )
    rendered = _render_workflows(workflows, configs)
    config_suffix = f"{screen_path.stem}_{templates_path.stem}"
    for path in _write_workflows(rendered, out_dir, config_suffix):
        click.secho(f"Generated: {path}", fg="green")
