# just/workflows.just

set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load := true

repo_root := clean(source_directory() / "..")

configs_dir := env("CONFIGS_DIR", repo_root + "/configs")
templates_config := env("TEMPLATES_CONFIG", configs_dir + "/infra/templates.yaml")
screen_config := env("SCREEN_CONFIG", configs_dir + "/screens/pgk2-single-10m-lgbm-5r4k-painn-5r20k.yaml")

namespace := env("NAMESPACE", "workflows")
out_dir := env("OUT_DIR", repo_root + "/workflows/manifests")

workflows := "load-candidates-workflow sample-candidates-workflow preprocess-candidates-workflow featurize-candidates-workflow targets-workflow surrogate-stage1-workflow surrogate-stage2-workflow"
config_suffix := file_stem(screen_config) + "_" + file_stem(templates_config)

# List configured workflows and expected manifest paths
list:
    #!/usr/bin/env bash
    echo "WORKFLOWS"
    for wf in {{workflows}}; do
        echo "  $wf"
    done

# Generate Argo workflow manifests
generate priority="" pod_priority_class="":
    #!/usr/bin/env bash
    args=()
    for wf in {{workflows}}; do
        args+=(-w "$wf")
    done
    [ -n "{{priority}}" ] && args+=(--priority "{{priority}}")
    [ -n "{{pod_priority_class}}" ] && args+=(--pod-priority-class "{{pod_priority_class}}")
    echo "Generating workflows: {{workflows}}..."
    generate-workflows \
        "${args[@]}" \
        -o "{{out_dir}}" \
        -t "{{templates_config}}" \
        -s "{{screen_config}}" \
        --configs-dir "{{configs_dir}}"

# Generate and submit a single workflow to Argo
submit wf screen priority="" pod_priority_class="" watch="":
    #!/usr/bin/env bash
    screen_file="{{screen}}"
    case "$screen_file" in
        /*) ;;
        *)  screen_file="{{repo_root}}/${screen_file}" ;;
    esac

    screen_name="$(basename "$screen_file" .yaml)"
    templates_name="$(basename "{{templates_config}}" .yaml)"
    suffix="${screen_name}_${templates_name}"

    args=(-w "{{wf}}")
    [ -n "{{priority}}" ] && args+=(--priority "{{priority}}")
    [ -n "{{pod_priority_class}}" ] && args+=(--pod-priority-class "{{pod_priority_class}}")

    generate-workflows \
        "${args[@]}" \
        -o "{{out_dir}}" \
        -t "{{templates_config}}" \
        -s "$screen_file" \
        --configs-dir "{{configs_dir}}"

    manifest="{{out_dir}}/{{wf}}_${suffix}.yaml"
    if [ "{{watch}}" = "true" ] || [ "{{watch}}" = "1" ]; then
        argo submit -n "{{namespace}}" --watch "$manifest"
    else
        argo submit -n "{{namespace}}" "$manifest"
    fi

# Lint generated Argo workflow manifests
lint: generate
    #!/usr/bin/env bash
    echo "Linting generated manifests..."
    for wf in {{workflows}}; do
        argo lint "{{out_dir}}/${wf}_{{config_suffix}}.yaml"
    done

# Remove generated YAML manifests
clean:
    rm -f "{{out_dir}}"/*.yaml
    @echo "Cleaned up generated YAML files."
