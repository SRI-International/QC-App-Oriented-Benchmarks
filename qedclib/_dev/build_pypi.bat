@echo off
REM Build and publish qedclib to PyPI
REM Usage: build_pypi.bat          (build only)
REM        build_pypi.bat upload   (build and upload)
REM
REM Can run from anywhere — auto-navigates to repo root.
REM Builds from the release tag, not from this folder, so untracked files and
REM uncommitted changes are never packed.
REM Uses pyproject-qedclib.toml to build qedclib only.

REM Navigate to repo root (two levels up from qedclib/_dev/)
pushd "%~dp0..\.."

echo === Building qedclib package ===

REM Clean previous builds
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist qedclib.egg-info rmdir /s /q qedclib.egg-info

REM Copy the release tag (version from pyproject-qedclib.toml) to a temporary folder
for /f "tokens=2 delims== " %%v in ('findstr /b /c:"version = " pyproject-qedclib.toml') do set VERSION=%%~v
set REPO=%CD%
for /f "delims=" %%d in ('python -c "import tempfile; print(tempfile.mkdtemp())"') do set SRC=%%d
pushd "%SRC%"
git -C "%REPO%" archive -o "%SRC%\src.tar" v%VERSION% -- . ":!doc" && tar -xf src.tar
if errorlevel 1 (
    echo.
    echo === Could not copy tag v%VERSION% - commit and tag the release first, see RELEASE.md step 4 ===
    popd
    rmdir /s /q "%SRC%"
    popd
    exit /b 1
)
copy /y "%REPO%\pyproject-qedclib.toml" pyproject.toml >nul

REM Build there; the packages go to dist\ in the repo
python -m build --no-isolation --outdir "%REPO%\dist"
set BUILD_RC=%errorlevel%
popd
rmdir /s /q "%SRC%"

if %BUILD_RC% neq 0 (
    echo.
    echo === Build FAILED ===
    popd
    exit /b %BUILD_RC%
)

echo.
echo === Build complete ===
dir dist\

if "%1"=="upload" (
    echo.
    echo === Uploading to PyPI ===
    twine upload dist/*
) else (
    echo.
    echo To upload: build_pypi.bat upload
)

popd
