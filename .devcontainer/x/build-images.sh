#!/usr/bin/env bash
# Builds x-base -> x-curobo before the devcontainer starts.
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

build_if_needed "x-curobo${IMAGE_SUFFIX}" \
    --network host \
    -f "${REPO_ROOT}/docker/Dockerfile.curobo" \
    --build-arg DOCKER_NAME_SUFFIX="${IMAGE_SUFFIX}" \
    --build-arg CUROBO_COMMIT_ARG="${CUROBO_COMMIT}" \
    -t "x-curobo${IMAGE_SUFFIX}" \
    "${REPO_ROOT}"

echo "[devcontainer] Images ready."

# X11 forwarding: generate a magic-cookie xauth file the compose file mounts
# into the container as XAUTHORITY. Best-effort -- don't fail the whole
# initializeCommand if there's no host X session (e.g. headless dev server).
touch /tmp/.docker.xauth
xauth nlist "${DISPLAY:-:0}" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f /tmp/.docker.xauth nmerge - 2>/dev/null || true
