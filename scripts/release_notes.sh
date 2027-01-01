#!/usr/bin/env bash
# Print the CHANGELOG.md section of a release tag, with links that work outside the
# repository. Fails unless the tag is
# v${TUDA_VERSION_STRING} and the section exists.
#   scripts/release_notes.sh v0.2.0-alpha.1
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:?release tag}
BASE=$(sed -nE 's/^project\(TUDA VERSION ([0-9.]+) .*/\1/p' CMakeLists.txt)
SUFFIX=$(sed -nE 's/^set\(TUDA_VERSION_STRING "\$\{PROJECT_VERSION\}(.*)"\)/\1/p' CMakeLists.txt)
[ -n "$BASE" ] || { echo "cannot read the version in CMakeLists.txt" >&2; exit 1; }
if [ "$TAG" != "v$BASE$SUFFIX" ]; then
  echo "tag $TAG does not match the version $BASE$SUFFIX in CMakeLists.txt" >&2
  exit 1
fi
NOTES=$(awk -v h="## $BASE$SUFFIX" '
  /^## / { on = ($0 == h || index($0, h " ") == 1); next }
  on' CHANGELOG.md)
[ -n "${NOTES//[[:space:]]/}" ] || { echo "CHANGELOG.md has no section \"## $BASE$SUFFIX\"" >&2; exit 1; }
printf '%s\n' "$NOTES" | sed -E "s#\]\(([^):]+)\)#](https://github.com/Komivu/TUDA/blob/$TAG/\1)#g"
