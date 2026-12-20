#!/bin/bash
# Build and publish qedclib to PyPI
# Usage: ./build_pypi.sh          (build only)
#        ./build_pypi.sh upload   (build and upload)
#
# Can run from anywhere — auto-navigates to repo root.
# Builds from the release tag, not from this folder, so untracked files and
# uncommitted changes are never packed.
# Uses pyproject-qedclib.toml to build qedclib only.

# Navigate to repo root (two levels up from qedclib/_dev/)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

echo "=== Building qedclib package ==="

# Clean previous builds
rm -rf dist/ build/ qedclib.egg-info/

# Copy the release tag (version from pyproject-qedclib.toml) to a temporary folder
VERSION=$(sed -n 's/^version = "\(.*\)".*/\1/p' pyproject-qedclib.toml)
REPO="$PWD"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT
if ! (git archive -o "$SRC/src.tar" "v$VERSION" -- . ':!doc' && cd "$SRC" && tar -xf src.tar); then
    echo ""
    echo "=== Could not copy tag v$VERSION - commit and tag the release first, see RELEASE.md step 4 ==="
    exit 1
fi
cp pyproject-qedclib.toml "$SRC/pyproject.toml"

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
    echo "To upload: ./build_pypi.sh upload"
fi
