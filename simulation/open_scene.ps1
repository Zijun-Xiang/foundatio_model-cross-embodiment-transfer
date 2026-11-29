$ErrorActionPreference = 'Stop'
$sceneProjectRoot = Split-Path -Parent $PSScriptRoot
& (Join-Path $sceneProjectRoot '.venv-sim\Scripts\python.exe') (Join-Path $PSScriptRoot 'preview.py') --viewer
