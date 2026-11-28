#!/usr/bin/env bash
# Usage: ./run.sh build | start <make-target> [VAR=value ...] | status | follow [run] | stop <run> | clean | shell
set -euo pipefail
cd "$(dirname "$0")"

ENGINE="${ENGINE:-docker}"
IMAGE="${IMAGE:-robust-ap:latest}"
LOGS="$PWD/logs"
mkdir -p data results logs

revision() {
    local rev
    rev="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    if [ "$rev" != unknown ] && ! git diff --quiet HEAD 2>/dev/null; then
        rev="$rev-dirty"
    fi
    echo "$rev"
}

stamp() {
    date -u +%Y%m%d-%H%M%S
}

known_target() {
    local line regex
    while IFS= read -r line; do
        regex="${line%%:*}"
        regex="^${regex//%/[a-z0-9-]+}$"
        [[ "$1" =~ $regex ]] && return 0
    done < <(grep -E '^[a-z%][a-z0-9%-]*:' Makefile)
    return 1
}

targets() {
    grep -E '^[a-z%][a-z0-9%-]*:' Makefile | cut -d: -f1 | sed 's/%/<method>/' | tr '\n' ' '
}

identity() {
    if [ "$ENGINE" = podman ]; then
        echo "--userns=keep-id"
    else
        echo "--user=$(id -u):$(id -g)"
    fi
}

if [ "$(id -u)" -eq 0 ]; then
    echo "warning: running as root, so outputs will belong to root and git may not report the revision. Prefer adding your user to the docker group." >&2
fi

MOUNTS=(-v "$PWD/data:/work/data" -v "$PWD/results:/work/results" -v "$LOGS:/work/logs")
CPUS=()
if [ -n "${CPUSET:-}" ]; then
    CPUS=(--cpuset-cpus="$CPUSET")
fi

build() {
    local log
    log="$LOGS/build-$(stamp).log"
    nohup "$ENGINE" build --build-arg RAP_COMMIT="$(revision)" -t "$IMAGE" . > "$log" 2>&1 &
    echo "building $IMAGE in the background, log: $log"
}

start() {
    local target="${1:?usage: ./run.sh start <make-target> [VAR=value ...]}"
    shift
    if ! known_target "$target"; then
        echo "unknown target '$target'. Targets: $(targets)" >&2
        exit 2
    fi
    local name log
    name="rap-$target-$(stamp)"
    log="$LOGS/$name.log"
    if [ -n "$("$ENGINE" ps -q --filter "name=rap-$target-")" ]; then
        echo "a '$target' run is already active, see ./run.sh status" >&2
        exit 1
    fi
    local built current
    built="$("$ENGINE" image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$IMAGE")"
    current="$(revision)"
    {
        echo "# run:      $name"
        echo "# command:  make $target $*"
        echo "# started:  $(date -u -Is)"
        echo "# image:    $IMAGE $("$ENGINE" image inspect --format '{{ .Id }}' "$IMAGE")"
        echo "# revision: image $built, working tree $current"
        echo "# cpuset:   ${CPUSET:-all}"
    } > "$log"
    if [ "$built" != "$current" ]; then
        echo "warning: image built from $built, working tree at $current: run ./run.sh build" | tee -a "$log" >&2
    fi
    "$ENGINE" run -d --restart=on-failure:5 --name "$name" "$(identity)" "${MOUNTS[@]}" ${CPUS[@]+"${CPUS[@]}"} "$IMAGE" \
        bash scripts/in_container.sh "$name" "$target" "$@" > /dev/null
    echo "started $name, log: $log"
}

status() {
    "$ENGINE" ps -a --filter "name=rap-" --format 'table {{ .Names }}\t{{ .Status }}'
    local id
    for id in $("$ENGINE" ps -a -q --filter "name=rap-" --filter "status=exited"); do
        "$ENGINE" inspect --format '{{ .Name }}: exit {{ .State.ExitCode }}, out of memory {{ .State.OOMKilled }}, restarts {{ .RestartCount }}' "$id"
    done
    echo
    local log
    while IFS= read -r log; do
        echo "$(basename "$log"): $(tail -n 1 "$log")"
    done < <(ls -t "$LOGS"/*.log 2>/dev/null | head -n 5)
}

follow() {
    local log
    if [ $# -eq 0 ]; then
        log="$(ls -t "$LOGS"/*.log | head -n 1)"
    elif [ -f "$1" ]; then
        log="$1"
    else
        log="$LOGS/$1.log"
    fi
    tail -n 50 -f "$log"
}

stop() {
    "$ENGINE" rm -f "${1:?usage: ./run.sh stop <run>}" > /dev/null
    echo "stopped and removed $1, its log stays in logs/$1.log"
}

clean() {
    local id
    for id in $("$ENGINE" ps -a -q --filter "name=rap-" --filter "status=exited"); do
        "$ENGINE" rm "$id" > /dev/null
    done
}

shell() {
    "$ENGINE" run --rm -it "$(identity)" "${MOUNTS[@]}" "$IMAGE" bash
}

case "${1:-}" in
    build) build ;;
    start) shift; start "$@" ;;
    status) status ;;
    follow) shift; follow "$@" ;;
    stop) shift; stop "$@" ;;
    clean) clean ;;
    shell) shell ;;
    *) sed -n '2s/^# //p' "$0" >&2; exit 2 ;;
esac
