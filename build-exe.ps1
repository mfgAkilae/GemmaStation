# Builds Gemma-Station.exe (one file, no console window) with PyInstaller.
#   .\build-exe.ps1                 build into .\dist
#   .\build-exe.ps1 -Release        build, then write dist\Gemma-Station-Setup-<version>.exe + SHA256
#   .\build-exe.ps1 -SkipTests      skip the unit tests before building
param(
    [switch]$Release,
    [switch]$SkipTests,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$build = Join-Path $PSScriptRoot '.build'
$venvPython = Join-Path $build 'venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    & $Python -m venv (Join-Path $build 'venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the build venv.' }
}
& $venvPython -m pip install --quiet --disable-pip-version-check 'pyinstaller>=6.10,<7'
if ($LASTEXITCODE -ne 0) { throw 'Could not install PyInstaller.' }

if (-not $SkipTests) {
    & $venvPython -m unittest discover -s tests
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed; no exe built.' }
}

$icon = Join-Path $build 'gemma-station.ico'
& $venvPython make_icon.py $icon
if ($LASTEXITCODE -ne 0) { throw 'Could not render the icon.' }

& $venvPython -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name 'Gemma-Station' --icon $icon `
    --add-data "$(Join-Path $PSScriptRoot 'gemma_station\dashboard.html');gemma_station" `
    --add-data "$(Join-Path $PSScriptRoot 'gemma_station\templates\gemma4-canonical-2026-07-09.jinja');gemma_station\templates" `
    --add-data "$(Join-Path $PSScriptRoot 'engine.env');." `
    --distpath (Join-Path $PSScriptRoot 'dist') `
    --workpath (Join-Path $build 'work') --specpath $build `
    run-station.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

$exe = Join-Path $PSScriptRoot 'dist\Gemma-Station.exe'
Write-Host "Built: $exe ($([math]::Round((Get-Item $exe).Length / 1MB, 1)) MB)"
if ($Release) {
    $version = (& $venvPython -c "import gemma_station; print(gemma_station.__version__)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $version) { throw 'Could not read the version.' }
    $setup = Join-Path $PSScriptRoot "dist\Gemma-Station-Setup-$version.exe"
    Copy-Item $exe $setup -Force
    $hash = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
    Set-Content -Path "$setup.sha256" -Value "$hash  $(Split-Path $setup -Leaf)" -Encoding ascii
    Write-Host "Release: $setup ($([math]::Round((Get-Item $setup).Length / 1MB, 1)) MB)"
    Write-Host "SHA256:  $hash"
}
