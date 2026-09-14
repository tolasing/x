#!/usr/bin/env bash
# Builds the x + cuRobo development images before the devcontainer starts.
# Runs on the HOST via devcontainer initializeCommand.
# Pass --force to rebuild all images even if they already exist locally.
set -e

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_FILE="${REPO_ROOT}/docker/.env.base"
CUROBO_ENV_FILE="${REPO_ROOT}/docker/.env.curobo"

FORCE=0
for arg in "$@"; do [[ "$arg" == "--force" ]] && FORCE=1; done

build_if_needed() {
    local image="$1"; shift
    if [[ "$FORCE" -eq 0 ]] && docker image inspect "${image}" > /dev/null 2>&1; then
        echo "[devcontainer] ${image} already exists, skipping build. (pass --force to rebuild)"
        return
    fi
    echo "[devcontainer] Building ${image}..."
    docker build "$@"
}

source "${ENV_FILE}"
source "${CUROBO_ENV_FILE}"

# Tagged with the Isaac Sim version pin (dots stripped), not a bare name --
# docker image tags are global on this machine, NOT git-branch-scoped, and
# this branch is pinned to a different Isaac Sim version than main (see
# docker/.env.base). Without this, opening this devcontainer after main's
# (or vice versa) would silently reuse/overwrite the other branch's image
# under the same bare tag -- confirmed as a real risk this session, not a
# hypothetical. Keep in sync with ISAACSIM_VERSION if that's bumped again.
IMAGE_SUFFIX="-${ISAACSIM_VERSION//./}"

build_if_needed "x-base${IMAGE_SUFFIX}" \
    --network host \
    -f "${REPO_ROOT}/docker/Dockerfile.base" \
    --build-arg ISAACSIM_BASE_IMAGE_ARG="${ISAACSIM_BASE_IMAGE}" \
    --build-arg ISAACSIM_VERSION_ARG="${ISAACSIM_VERSION}" \
    --build-arg ISAACSIM_ROOT_PATH_ARG="${DOCKER_ISAACSIM_ROOT_PATH}" \
    --build-arg DOCKER_X_PATH_ARG="${DOCKER_X_PATH}" \
    --build-arg DOCKER_USER_HOME_ARG="${DOCKER_USER_HOME}" \
    -t "x-base${IMAGE_SUFFIX}" \
    "${REPO_ROOT}"

echo "[devcontainer] Plain Isaac Sim/Newton image ready: x-base${IMAGE_SUFFIX}."

# cuRobo on top of the base image. DOCKER_NAME_SUFFIX is what
# Dockerfile.curobo's `FROM x-base${DOCKER_NAME_SUFFIX}` resolves against, so it
# has to match the suffixed base tag built above.
#
# This layer installs a CUDA 12.8 toolkit (~4 GB) and then COMPILES cuRobo's
# CUDA kernels from source, so a cold build takes a long while -- far longer
# than the Isaac Lab one. It is cached like any other layer; only a changed
# CUROBO_COMMIT / CUROBO_TORCH_VERSION / CUROBO_CUDA_ARCH forces the recompile.
build_if_needed "x-curobo${IMAGE_SUFFIX}" \
    --network host \
    -f "${REPO_ROOT}/docker/Dockerfile.curobo" \
    --build-arg DOCKER_NAME_SUFFIX="${IMAGE_SUFFIX}" \
    --build-arg CUROBO_COMMIT_ARG="${CUROBO_COMMIT}" \
    --build-arg CUROBO_TORCH_VERSION_ARG="${CUROBO_TORCH_VERSION}" \
    --build-arg CUROBO_CUDA_ARCH_ARG="${CUROBO_CUDA_ARCH}" \
    -t "x-curobo${IMAGE_SUFFIX}" \
    "${REPO_ROOT}"

echo "[devcontainer] cuRobo image ready: x-curobo${IMAGE_SUFFIX} (${CUROBO_COMMIT:0:12}, torch ${CUROBO_TORCH_VERSION}, arch ${CUROBO_CUDA_ARCH})."

# X11 forwarding: generate a magic-cookie xauth file the compose file mounts
# into the container as XAUTHORITY. Best-effort -- don't fail the whole
# initializeCommand if there's no host X session (e.g. headless dev server).
# This profile's whole point is a target dragged in the GUI, so without a
# display there is nothing to drag: CLAUDE.md records that a GUI launch hangs
# in omni.kit.renderer.core waiting on a display connection if this is missing.
touch /tmp/.docker.xauth
xauth nlist "${DISPLAY:-:0}" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f /tmp/.docker.xauth nmerge - 2>/dev/null || true
