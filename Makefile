# Makefile

REGISTRY ?= registry.nebula.lan:5000
IMAGE_PREFIX := $(REGISTRY)/lynceus

TEMPLATES_CONFIG ?= conf/templates.yaml
CANDIDATES_CONFIG ?= conf/candidates.yaml
SCREEN_CONFIG ?= conf/screen/pgk2/pgk2-1m-100k-valid-5-rounds-8k-funnel.yaml

NAMESPACE ?= workflows
VERSION ?= 0.1.0

WORKFLOWS ?= load-candidates-workflow sample-candidates-workflow preprocess-candidates-workflow featurize-candidates-workflow targets-workflow surrogate-stage1-workflow surrogate-stage2-workflow
OUT_DIR ?= workflows/manifests

PRIORITY ?=
POD_PRIORITY_CLASS ?=

DEFAULT_PLATFORMS := linux/amd64,linux/arm64
IMAGES := candidates targets lynceus-dock surrogate-model-cpu surrogate-model-gpu

lynceus-dock_PLATFORMS := linux/amd64

surrogate-model-cpu_PROJECT := surrogate-model
surrogate-model-cpu_TAG_SUFFIX := -cpu
surrogate-model-cpu_BUILD_ARGS := --build-arg BASE_TARGET=cpu

surrogate-model-gpu_PROJECT := surrogate-model
surrogate-model-gpu_TAG_SUFFIX := -gpu
surrogate-model-gpu_BUILD_ARGS := --build-arg BASE_TARGET=gpu
surrogate-model-gpu_PLATFORMS := linux/amd64

project = $(or $($*_PROJECT),$*)
platforms = $(or $($*_PLATFORMS),$(DEFAULT_PLATFORMS))
image = $(IMAGE_PREFIX)/$(project):$(VERSION)$($*_TAG_SUFFIX)

BUILD_TARGETS := $(addprefix build-,$(IMAGES))
PUSH_TARGETS := $(addprefix push-,$(IMAGES))
BUILD_AND_PUSH_TARGETS := $(addprefix build-and-push-,$(IMAGES))

.PHONY: $(BUILD_TARGETS) $(PUSH_TARGETS) $(BUILD_AND_PUSH_TARGETS) clean lint lint-python lint-argo generate generate-workflows submit-workflows docs

$(BUILD_TARGETS): build-%:
	docker buildx build --load \
		--platform $(platforms) \
		$($*_BUILD_ARGS) \
		-f projects/$(project)/Dockerfile \
		-t $(image) .

$(PUSH_TARGETS): push-%: build-%
	docker push $(image)

$(BUILD_AND_PUSH_TARGETS): build-and-push-%: push-%

setup-argo:
	$(MAKE) -C infra/argo all WORKFLOW_NAMESPACE=$(NAMESPACE)

generate-workflows:
	@echo "Generating workflows: $(WORKFLOWS)..."
	generate-workflows \
		$(foreach wf,$(WORKFLOWS),-w $(wf)) \
		-o $(OUT_DIR) \
		-t $(TEMPLATES_CONFIG) \
		-c $(CANDIDATES_CONFIG) \
		-s $(SCREEN_CONFIG) \
		$(if $(PRIORITY),--priority $(PRIORITY)) \
		$(if $(POD_PRIORITY_CLASS),--pod-priority-class $(POD_PRIORITY_CLASS))

CONFIG_SUFFIX := $(basename $(notdir $(CANDIDATES_CONFIG)))_$(basename $(notdir $(TEMPLATES_CONFIG)))_$(basename $(notdir $(SCREEN_CONFIG)))

submit-workflows: generate-workflows
	@echo "Submitting workflows: $(WORKFLOWS) to namespace $(NAMESPACE)..."
	@set -e; for wf in $(WORKFLOWS); do \
		argo submit -n $(NAMESPACE) "$(OUT_DIR)/$${wf}_$(CONFIG_SUFFIX).yaml"; \
	done

generate: generate-workflows

lint-argo: generate
	@echo "Linting generated manifests..."
	@set -e; for wf in $(WORKFLOWS); do \
		argo lint "$(OUT_DIR)/$${wf}_$(CONFIG_SUFFIX).yaml"; \
	done

lint-python:
	ruff check --fix .

lint-yaml:
	yamllint .

lint: lint-python lint-argo lint-yaml


clean:
	rm -f $(OUT_DIR)/*.yaml
	@echo "Cleaned up generated YAML files."

docs:
	uv run --group docs zensical serve
