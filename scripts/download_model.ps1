@echo off
setlocal enabledelayedexpansion

set SCRIPT_DIR=%~dp0
set REPO_ROOT=%SCRIPT_DIR%..

set MODEL_NAME=gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2
set MODEL_DIR=%1
if "%MODEL_DIR%"=="" set MODEL_DIR=%REPO_ROOT%\models\%MODEL_NAME%
set KAGGLE_URL=https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct

echo === Gemma 4 31B QAT model setup ===
echo Target directory: %MODEL_DIR%
echo.

if exist "%MODEL_DIR%\model.safetensors" (
    echo Model already present at %MODEL_DIR% -- skipping download.
    goto :eof
)

if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"

where kaggle >nul 2>nul
if %ERRORLEVEL%==0 (
    echo Downloading via Kaggle CLI...
    kaggle models instances versions download google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 -p "%MODEL_DIR%" --unzip
) else (
    echo Kaggle CLI not found.
    echo Install it with: pip install kaggle
    echo Then configure your API token at %%USERPROFILE%%\.kaggle\kaggle.json
    echo Or download manually from:
    echo   %KAGGLE_URL%
    echo and extract the archive into: %MODEL_DIR%
    exit /b 1
)

echo.
echo Verifying expected files...
for %%F in (chat_template.jinja config.json generation_config.json model.safetensors processor_config.json tokenizer.json tokenizer_config.json) do (
    if exist "%MODEL_DIR%\%%F" (
        echo   OK: %%F
    ) else (
        echo   MISSING: %%F
    )
)

echo.
echo Done. Model available at: %MODEL_DIR%