# justfile

set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load := true

mod images 'just/images.just'
mod workflows 'just/workflows.just'

namespace := env("NAMESPACE", "workflows")

default: list

list:
    @just --list
    @echo ""
    @echo "images:"
    @just images list
    @echo ""
    @just workflows list

setup-argo:
    $(which make) -C infra/argo all WORKFLOW_NAMESPACE="{{namespace}}"

lint-python:
    uv run ruff check --fix .

lint-yaml:
    yamllint .

lint: lint-python lint-yaml
    @just workflows lint

clean:
    @just workflows clean

docs:
    uv run --group docs zensical serve
