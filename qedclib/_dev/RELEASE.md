# Release Checklist

Step-by-step instructions for publishing a new version. All build scripts are in `qedclib/_dev/`.

---

## 1. Bump Version Numbers

Update the version string in **all 5 files**:

| File | Field |
|------|-------|
| `pyproject.toml` | `version = "X.Y.Z"` |
| `pyproject-qedclib.toml` | `version = "X.Y.Z"` |
| `qedclib/pyproject.toml` | `version = "X.Y.Z"` |
| `qedclib/__init__.py` | `__version__ = "X.Y.Z"` |
| `doc/docs/about.md` | `Current version: **X.Y.Z**` |

**Important:** `pyproject-qedclib.toml` and `qedclib/pyproject.toml` must stay in sync.
If you change package metadata (authors, description, URLs, classifiers), update **both** files.

## 2. Update Release Notes

Add a new section to `doc/docs/release_notes.md` under the current major version heading:

```markdown
### Release X.Y.Z - DD Mon YYYY

- Change description
- Change description
```

## 3. Rebuild the Documentation

Build the docs before tagging, so the release commit includes the updated `doc/site/`:

```bash
cd doc
python -m mkdocs build
cd ..
```

Don't run `mkdocs gh-deploy`. The GitHub Action `.github/workflows/deploy_docs.yml` builds and
deploys the docs to GitHub Pages whenever a change under `doc/` reaches `master`. A manual
`gh-deploy` after that is rejected, because gh-pages has already moved on.

## 4. Commit, Merge and Tag

Commit the version files, release notes and `doc/site/` together, adding files by name (the repo
has many untracked files, so avoid `git add -A`):

```bash
git add pyproject.toml pyproject-qedclib.toml qedclib/pyproject.toml qedclib/__init__.py doc/docs/ doc/site/
git commit -m "Bump version to X.Y.Z; release notes; docs site"
git push
```

If the work is on a branch, open a pull request to `master` and merge it. Then tag the merged
commit on `master`:

```bash
git checkout master
git pull
git tag vX.Y.Z
git push --tags
```

## 5. Build PyPI Packages

Two packages are published separately. Both scripts auto-navigate to the repo root.

The scripts build from the release tag `vX.Y.Z` (the version in the pyproject file), in a temporary folder, and put the
packages in `dist/`. Untracked files and uncommitted changes in your folder are never packed. They stop if the tag
doesn't exist, so do step 4 first.

### qedclib (standalone execution engine)

Uses `pyproject-qedclib.toml` in place of `pyproject.toml`, in the temporary folder only.

```bash
qedclib\_dev\build_pypi.bat              # Windows (build only)
qedclib\_dev\build_pypi.bat upload       # Windows (build and upload)
./qedclib/_dev/build_pypi.sh             # Linux
./qedclib/_dev/build_pypi.sh upload      # Linux
```

Verify before uploading:

- [ ] `dist/` contains `qedclib-X.Y.Z-py3-none-any.whl` and `qedclib-X.Y.Z.tar.gz`
- [ ] Package name is `qedclib` (not `qedcbench`)
- [ ] Version in the filename matches what you bumped

Quick metadata check:

```bash
python -c "import zipfile; z=zipfile.ZipFile('dist/qedclib-X.Y.Z-py3-none-any.whl'); print(z.read('qedclib-X.Y.Z.dist-info/METADATA').decode()[:500])"
```

### qedcbench (full suite: qedclib + qedcbench + benchmarks)

Uses the top-level `pyproject.toml`.

```bash
qedclib\_dev\build_pypi_qedcbench.bat              # Windows (build only)
qedclib\_dev\build_pypi_qedcbench.bat upload       # Windows (build and upload)
./qedclib/_dev/build_pypi_qedcbench.sh             # Linux
./qedclib/_dev/build_pypi_qedcbench.sh upload      # Linux
```

Verify before uploading:

- [ ] `dist/` contains `qedcbench-X.Y.Z-py3-none-any.whl` and `qedcbench-X.Y.Z.tar.gz`
- [ ] Package contains both `qedclib/` and `qedcbench/` directories

## 6. Verify on PyPI

- https://pypi.org/project/qedclib/ — standalone engine
- https://pypi.org/project/qedcbench/ — full benchmark suite

Check that version, author, description, and README render correctly on both.

## 7. Update Local Install

```bash
pip install -e .
python -c "import qedclib; print(qedclib.__version__)"
```

---

## Notes

- **Versioning:** Use semantic versioning. Patch (X.Y.Z+1) for bug fixes and small additions. Minor (X.Y+1.0) for new features. Major (X+1.0.0) for breaking changes.
- **Two PyPI packages:** `qedclib` (standalone engine) and `qedcbench` (full suite including qedclib). Each has its own build script. Version numbers should stay in sync.
- **Two pyproject files for qedclib:** `qedclib/pyproject.toml` is the source of truth. `pyproject-qedclib.toml` is a copy at the repo root needed because `python -m build` must run from the top level to find the `qedclib/` package directory. The build script uses it in its temporary folder.
- **Build order:** Build qedclib first, verify, then build qedcbench. If either fails, don't upload the other.
- **TestPyPI:** To test before a real publish: `twine upload --repository testpypi dist/*`
