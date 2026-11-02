#!/bin/bash
# Test a snapshot of the working tree in the testbed worktree, so editing can go on.
#
#   scripts/golden_snapshot.sh                         # goldens and experiment smoke
#   scripts/golden_snapshot.sh tests/learning -m "not slow"
#
# One-time setup: git worktree add --detach ../hydra-testbed HEAD && (cd ../hydra-testbed && uv sync --group dev)
# Each run lands in ../hydra-testbed/.snapshots/<id>/ with head.txt, diff.patch, pytest.log, status.
# Runs queue: a second snapshot waits for the first to finish.
set -euo pipefail

SRC=$(git rev-parse --show-toplevel)
BED=${HYDRA_TESTBED:-$(dirname "$SRC")/hydra-testbed}
ARGS=("$@")
[ ${#ARGS[@]} -eq 0 ] && ARGS=(tests/golden experiments/smoke -n 2)

[ -d "$BED/.git" ] || [ -f "$BED/.git" ] || { echo "no testbed at $BED; see the setup line in $0" >&2; exit 1; }

head=$(git -C "$SRC" rev-parse --short HEAD)
PATHS=(hydra tests pyproject.toml experiments/smoke "experiments/*.py")
diff=$(git -C "$SRC" diff HEAD -- "${PATHS[@]}")
untracked=$(git -C "$SRC" ls-files --others --exclude-standard -- "${PATHS[@]}")
id="$(date +%Y%m%d-%H%M%S)-$head-$(printf '%s\n%s' "$diff" "$untracked" | sha1sum | cut -c1-8)"
out="$BED/.snapshots/$id"
mkdir -p "$out"
echo "$head" >"$out/head.txt"
printf '%s\n' "$diff" >"$out/diff.patch"
printf '%s\n' "$untracked" >"$out/untracked.txt"

lock="$BED/.snapshots/lock"
until mkdir "$lock" 2>/dev/null; do sleep 15; done
trap 'rmdir "$lock"' EXIT

# replace the testbed's code with the snapshot, tracked and untracked files alike;
# experiment scripts are overwritten in place (their LFS results stay pointers there)
rm -rf "$BED/hydra" "$BED/tests" "$BED/experiments/smoke"
# files deleted in the working tree are still listed as tracked; copy only those that exist
(cd "$SRC" && git ls-files --cached --others --exclude-standard -- "${PATHS[@]}" | while IFS= read -r f; do [ -e "$f" ] && printf '%s
' "$f"; done | tar -cf - -T -) | tar -xf - -C "$BED"
(cd "$BED" && uv sync --group dev --quiet)

echo "snapshot $id: running ${ARGS[*]}"
if (cd "$BED" && CUDA_VISIBLE_DEVICES="" uv run pytest -o addopts="" -q "${ARGS[@]}") >"$out/pytest.log" 2>&1; then
	echo pass >"$out/status"
else
	echo fail >"$out/status"
fi
echo "snapshot $id: $(cat "$out/status")"
tail -25 "$out/pytest.log"
