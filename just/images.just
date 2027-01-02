# just/images.just

set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load := true

registry := env("REGISTRY", "registry.nebula.lan:5000")
image_prefix := registry + "/lynceus"
version := env("VERSION", "0.1.0")
images := "candidates targets lynceus-dock surrogate-model-cpu surrogate-model-gpu"

_project img:
    @case "{{img}}" in \
        surrogate-model-cpu|surrogate-model-gpu) echo "surrogate-model" ;; \
        *) echo "{{img}}" ;; \
    esac

_tag img:
    @case "{{img}}" in \
        surrogate-model-cpu) echo "{{version}}-cpu" ;; \
        surrogate-model-gpu) echo "{{version}}-gpu" ;; \
        *) echo "{{version}}" ;; \
    esac

_platforms img:
    @case "{{img}}" in \
        lynceus-dock|surrogate-model-gpu) echo "linux/amd64" ;; \
        *) echo "linux/amd64,linux/arm64" ;; \
    esac

_build_args img:
    @case "{{img}}" in \
        surrogate-model-cpu) echo "--build-arg BASE_TARGET=cpu" ;; \
        surrogate-model-gpu) echo "--build-arg BASE_TARGET=gpu" ;; \
        *) echo "" ;; \
    esac

build img platform="linux/amd64":
    #!/usr/bin/env bash
    project="$(just --justfile {{source_file()}} _project "{{img}}")"
    tag="$(just --justfile {{source_file()}} _tag "{{img}}")"
    extra_args="$(just --justfile {{source_file()}} _build_args "{{img}}")"
    docker buildx build --load \
        --platform "{{platform}}" \
        $extra_args \
        -f "projects/${project}/Dockerfile" \
        -t "{{image_prefix}}/${project}:${tag}" .

push img:
    #!/usr/bin/env bash
    project="$(just --justfile {{source_file()}} _project "{{img}}")"
    tag="$(just --justfile {{source_file()}} _tag "{{img}}")"
    docker push "{{image_prefix}}/${project}:${tag}"

release img:
    #!/usr/bin/env bash
    project="$(just --justfile {{source_file()}} _project "{{img}}")"
    tag="$(just --justfile {{source_file()}} _tag "{{img}}")"
    platforms="$(just --justfile {{source_file()}} _platforms "{{img}}")"
    extra_args="$(just --justfile {{source_file()}} _build_args "{{img}}")"
    docker buildx build --push \
        --platform "$platforms" \
        $extra_args \
        -f "projects/${project}/Dockerfile" \
        -t "{{image_prefix}}/${project}:${tag}" .

build-all:
    @for img in {{images}}; do just --justfile {{source_file()}} build "$img"; done

release-all:
    @for img in {{images}}; do just --justfile {{source_file()}} release "$img"; done
