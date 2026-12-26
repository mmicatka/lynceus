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

.PHONY: build push build-* clean lint lint-python lint-argo generate generate-workflows submit-workflows docs

build-candidates:
	docker buildx build --platform linux/amd64,linux/arm64 -f projects/candidates/Dockerfile -t $(IMAGE_PREFIX)/candidates:$(VERSION) .

build-targets:
	docker buildx build --platform linux/amd64,linux/arm64 -f projects/targets/Dockerfile -t $(IMAGE_PREFIX)/targets:$(VERSION) .

build-lynceus-dock:
	docker buildx build --platform linux/amd64 -f projects/lynceus-dock/Dockerfile -t $(IMAGE_PREFIX)/lynceus-dock:$(VERSION) .

build-surrogate-model-cpu:
	docker buildx build --platform linux/amd64,linux/arm64 \
		--build-arg BASE_TARGET=cpu \
		-f projects/surrogate-model/Dockerfile \
		-t $(IMAGE_PREFIX)/surrogate-model:$(VERSION)-cpu .

build-surrogate-model-gpu:
	docker buildx build --platform linux/amd64 \
		--build-arg BASE_TARGET=gpu \
		-f projects/surrogate-model/Dockerfile \
		-t $(IMAGE_PREFIX)/surrogate-model:$(VERSION)-gpu .

push-candidates:
	docker buildx build --platform linux/amd64,linux/arm64 --push -f projects/candidates/Dockerfile -t $(IMAGE_PREFIX)/candidates:$(VERSION) .

push-targets:
	docker buildx build --platform linux/amd64,linux/arm64 --push -f projects/targets/Dockerfile -t $(IMAGE_PREFIX)/targets:$(VERSION) .

push-lynceus-dock:
	docker buildx build --platform linux/amd64 --push -f projects/lynceus-dock/Dockerfile -t $(IMAGE_PREFIX)/lynceus-dock:$(VERSION) .

push-surrogate-model-cpu:
	docker buildx build --platform linux/amd64,linux/arm64 --push \
		--build-arg BASE_TARGET=cpu \
		-f projects/surrogate-model/Dockerfile \
		-t $(IMAGE_PREFIX)/surrogate-model:$(VERSION)-cpu .

push-surrogate-model-gpu:
	docker buildx build --platform linux/amd64 --push \
		--build-arg BASE_TARGET=gpu \
		-f projects/surrogate-model/Dockerfile \
		-t $(IMAGE_PREFIX)/surrogate-model:$(VERSION)-gpu .

build-and-push-candidates: build-candidates push-candidates
build-and-push-targets: build-targets push-targets
build-and-push-lynceus-dock: build-lynceus-dock push-lynceus-dock
build-and-push-surrogate-model-cpu: build-surrogate-model-cpu push-surrogate-model-cpu
build-and-push-surrogate-model-gpu: build-surrogate-model-gpu push-surrogate-model-gpu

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
