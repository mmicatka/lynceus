variable "REGISTRY" { default = "registry.nebula.lan:5000" }
variable "VERSION"  { default = "0.1.0" }

group "default" {
  targets = ["candidates", "targets", "lynceus-dock", "surrogate-model-cpu", "surrogate-model-gpu"]
}

target "_base" {
  context   = "."
  platforms = ["linux/amd64", "linux/arm64"]
}

target "candidates" {
  inherits   = ["_base"]
  dockerfile = "projects/candidates/Dockerfile"
  tags       = ["${REGISTRY}/lynceus/candidates:${VERSION}"]
}

target "targets" {
  inherits   = ["_base"]
  dockerfile = "projects/targets/Dockerfile"
  tags       = ["${REGISTRY}/lynceus/targets:${VERSION}"]
}

target "lynceus-dock" {
  inherits   = ["_base"]
  dockerfile = "projects/lynceus-dock/Dockerfile"
  platforms  = ["linux/amd64"]
  tags       = ["${REGISTRY}/lynceus/lynceus-dock:${VERSION}"]
}

target "surrogate-model-cpu" {
  inherits   = ["_base"]
  dockerfile = "projects/surrogate-model/Dockerfile"
  args       = { BASE_TARGET = "cpu" }
  tags       = ["${REGISTRY}/lynceus/surrogate-model:${VERSION}-cpu"]
}

target "surrogate-model-gpu" {
  inherits   = ["_base"]
  dockerfile = "projects/surrogate-model/Dockerfile"
  platforms  = ["linux/amd64"]
  args       = { BASE_TARGET = "gpu" }
  tags       = ["${REGISTRY}/lynceus/surrogate-model:${VERSION}-gpu"]
}
