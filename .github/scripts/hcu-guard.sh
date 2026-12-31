#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
set -euo pipefail

fail() {
  echo "::error::$1" >&2
  exit 1
}

# This file comes from the trusted workflow ref, never the PR checkout.
test "$GITHUB_RUN_ATTEMPT" = 1
for path in /var/run/docker.sock /run/containerd/containerd.sock /var/run/secrets/kubernetes.io/serviceaccount/token; do
  [[ ! -e "$path" ]] || fail "Unsafe runner access to $path"
done
caps=$(awk '/^CapEff:/ {print $2}' /proc/self/status)
[[ -n "$caps" ]] || fail "Missing capability information"
(( (16#$caps & 0x200000) == 0 )) || fail "Runner has CAP_SYS_ADMIN"

case "$1" in
  check) set -- true ;;
  build|test)
    [[ "$(git -c safe.directory="$PWD" rev-parse HEAD)" == "$SOURCE_SHA" ]] || fail "PR SHA changed"
    set -- bash ci_script/hcu.sh "$1" ;;
  *) exit 2 ;;
esac

# An ordinary directory on the job rootfs is private to the job. Never
# touch files on an injected volume or change the permissions on the host.
[[ ! -L /ci_public ]] || fail "Unexpected symlink at /ci_public"
if [[ ! -e /ci_public ]]; then
  exec "$@"
fi
[[ -d /ci_public ]] || fail "Unexpected file at /ci_public"
state=$(awk '
  $5 == "/" {root=1}
  $5 ~ /^\/ci_public(\/|$)/ {
    mounted=1
    if ($6 !~ /(^|,)ro(,|$)/) writable=1
  }
  END {
    if (!root) exit 1
    print writable ? "writable" : (mounted ? "read-only" : "local")
  }' /proc/self/mountinfo) || fail "Cannot verify /ci_public mount information"
echo "/ci_public mount state: $state"
if [[ "$state" == writable ]]; then
  echo "Isolating /ci_public in a private mount namespace"
  # A read-only empty tmpfs hides all shared files, including nested mounts.
  # Drop the namespace capabilities before invoking any PR code.
  if [[ "$1" == true ]]; then
    trap 'fail "Cannot isolate /ci_public. Remove the mount or make it read-only in the ARC job template."' ERR
  fi
  # ARC owns the Pod PID namespace and /proc. Only the mount view must change.
  unshare --user --map-root-user --mount bash -euc '
    mount --make-rprivate /
    mount -t tmpfs -o ro,nosuid,nodev,noexec,size=4k tmpfs /ci_public
    [[ ! -w /ci_public ]]
    exec setpriv --no-new-privs --bounding-set=-all -- "$@"
  ' hcu "$@"
  exit 0
fi
exec "$@"
