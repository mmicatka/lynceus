# just/images.just

set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load := true

registry := env("REGISTRY", "registry.nebula.lan:5000")
image_prefix := registry + "/lynceus"
version := env("VERSION", "0.1.0")
images := "candidates targets lynceus-dock surrogate-model-cpu surrogate-model-gpu"

repo_root := clean(source_directory() / "..")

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

list:
    #!/usr/bin/env bash
    printf '%-22s %-18s %-24s %s\n' "IMAGE" "TAG" "PLATFORMS" "REF"
    for img in {{images}}; do
        project="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _project "$img")"
        tag="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _tag "$img")"
        platforms="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _platforms "$img")"
        ref="{{image_prefix}}/${project}:${tag}"
        printf '%-22s %-18s %-24s %s\n' "$img" "$tag" "$platforms" "$ref"
    done

build img platform="linux/amd64":
    #!/usr/bin/env bash
    project="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _project "{{img}}")"
    tag="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _tag "{{img}}")"
    extra_args="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _build_args "{{img}}")"
    build_args=()
    if [ -n "$extra_args" ]; then
        read -r -a build_args <<< "$extra_args"
    fi
    docker buildx build --load \
        --platform "{{platform}}" \
        "${build_args[@]}" \
        -f "{{repo_root}}/projects/${project}/Dockerfile" \
        -t "{{image_prefix}}/${project}:${tag}" \
        "{{repo_root}}"

push img:
    #!/usr/bin/env bash
    project="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _project "{{img}}")"
    tag="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _tag "{{img}}")"
    docker push "{{image_prefix}}/${project}:${tag}"

release img:
    #!/usr/bin/env bash
    project="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _project "{{img}}")"
    tag="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _tag "{{img}}")"
    platforms="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _platforms "{{img}}")"
    extra_args="$(just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" _build_args "{{img}}")"
    build_args=()
    if [ -n "$extra_args" ]; then
        read -r -a build_args <<< "$extra_args"
    fi
    docker buildx build --push \
        --platform "$platforms" \
        "${build_args[@]}" \
        -f "{{repo_root}}/projects/${project}/Dockerfile" \
        -t "{{image_prefix}}/${project}:${tag}" \
        "{{repo_root}}"

build-all:
    @for img in {{images}}; do just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" build "$img"; done

release-all:
    @for img in {{images}}; do just --justfile "{{source_file()}}" --working-directory "{{repo_root}}" release "$img"; done
