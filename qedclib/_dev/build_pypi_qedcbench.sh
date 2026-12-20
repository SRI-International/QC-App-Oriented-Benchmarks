#!/bin/bash
# Build and publish qedcbench (full package: qedclib + qedcbench) to PyPI
# Usage: ./build_pypi_qedcbench.sh          (build only)
#        ./build_pypi_qedcbench.sh upload   (build and upload)
#
# Builds from the release tag, not from this folder, so untracked files and
# uncommitted changes are never packed.

# Navigate to repo root (two levels up from qedclib/_dev/)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

echo "=== Building qedcbench package ==="

# Clean previous builds
rm -rf dist/ build/ qedcbench.egg-info/

# Copy the release tag (version from pyproject.toml) to a temporary folder
VERSION=$(sed -n 's/^version = "\(.*\)".*/\1/p' pyproject.toml)
REPO="$PWD"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT
if ! (git archive -o "$SRC/src.tar" "v$VERSION" -- . ':!doc' && cd "$SRC" && tar -xf src.tar); then
    echo ""
    echo "=== Could not copy tag v$VERSION - commit and tag the release first, see RELEASE.md step 4 ==="
    exit 1
fi

# Build there; the packages go to dist/ in the repo
(cd "$SRC" && python -m build --no-isolation --outdir "$REPO/dist")

echo ""
echo "=== Build complete ==="
ls -l dist/

if [ "$1" = "upload" ]; then
    echo ""
    echo "=== Uploading to PyPI ==="
    twine upload dist/*
else
    echo ""
    echo "To upload: ./build_pypi_qedcbench.sh upload"
fi
