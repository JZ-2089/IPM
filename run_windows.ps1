param(
    [ValidateSet("check", "quick", "paper", "full-revision")]
    [string]$Mode = "quick",
    [switch]$SkipInstall,
    [int]$Jobs = 2
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$ResultRoot = Join-Path $Root "work\results"
$RuntimeRoot = Join-Path $ResultRoot "_runtime"
$DataRoot = Join-Path $RuntimeRoot "data"
$Venv = Join-Path $RuntimeRoot "venv"
$TempRoot = Join-Path $RuntimeRoot "tmp"
New-Item -ItemType Directory -Force -Path $DataRoot, $TempRoot | Out-Null
$env:TEMP = $TempRoot
$env:TMP = $TempRoot
$env:MPLCONFIGDIR = Join-Path $RuntimeRoot "matplotlib"
$env:PIP_NO_CACHE_DIR = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:FOURCHAMBER_ENVIRONMENT_JSON = Join-Path $ResultRoot "environment_check_$Mode.json"
$env:FOURCHAMBER_AUDIT_WARNINGS = "1"

function Invoke-LoggedNative {
    param([string]$Program, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    $PSNativeCommandUseErrorActionPreference = $false
    $Command = ConvertTo-Json -InputObject (@($Program) + $Arguments) -Compress
    Write-Host "[native command] $Command"
    & $Program @Arguments
    $Code = $LASTEXITCODE
    Write-Host "[native exit $Code] $Command"
    if ($Code -ne 0) { throw "Native command failed with exit code ${Code}: $Command" }
}

function Invoke-Python {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    if (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-LoggedNative py -3 @Arguments
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Invoke-LoggedNative python @Arguments
    } else {
        throw "Python 3 was not found. Install Python 3.11 or 3.12 and select 'Add Python to PATH'."
    }
}

if (-not (Test-Path $Venv)) {
    Invoke-Python -m venv $Venv
}

$Python = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Virtual-environment Python was not created." }

if (-not $SkipInstall) {
    Invoke-LoggedNative $Python -m pip install --upgrade pip
    Invoke-LoggedNative $Python -m pip install numpy pandas scipy matplotlib scikit-learn torch joblib
}

Invoke-LoggedNative $Python check_environment.py | Tee-Object -FilePath (Join-Path $ResultRoot "environment_check_$Mode.log")

if (-not (Test-Path (Join-Path $DataRoot "fourchamber\parameters.csv"))) {
    Invoke-LoggedNative $Python -c "import sys,tarfile; out=sys.argv[1]; tarfile.open('data/fourchamber.tar.xz','r:xz').extractall(out, filter='data'); print('Extracted:',out)" $DataRoot
}

$FourChamber = Join-Path $DataRoot "fourchamber"
if (-not (Test-Path (Join-Path $FourChamber "parameters.csv"))) {
    throw "Extraction succeeded, but work/data/fourchamber/parameters.csv was not found."
}

# Dataset verification is run in all modes.
Invoke-LoggedNative $Python scripts/verify_and_plot_fourchamber_gpe_dataset.py `
    --data-dir $DataRoot `
    --make-plots `
    --target-output "EDV,lv" `
    --plots-dir (Join-Path $ResultRoot "verification_plots") `
    --json-out (Join-Path $ResultRoot "verification_report.json")

if ($Mode -eq "check") {
    Write-Host "Check completed. See work/results/verification_report.json"
    exit 0
}

if ($Mode -eq "quick") {
    Invoke-LoggedNative $Python scripts/exp_revision_realdata.py `
        --data $FourChamber `
        --out (Join-Path $ResultRoot "revision_quick") `
        --target "EDV,lv" `
        --invert-param "a,v" `
        --quick `
        --skip-b `
        --jobs $Jobs

    Invoke-LoggedNative $Python scripts/train_physics_informed_fourchamber_surrogate.py `
        --source $DataRoot `
        --outdir (Join-Path $ResultRoot "model3_quick") `
        --mode both `
        --fold-index 0 `
        --epochs 150 `
        --warmup-epochs 30 `
        --ramp-epochs 50 `
        --lambda-physics 0.10 `
        --patience 40 `
        --seed 7 `
        --device cpu
}

if ($Mode -eq "paper") {
    Invoke-LoggedNative $Python scripts/exp_revision_realdata.py `
        --data $FourChamber `
        --out (Join-Path $ResultRoot "revision_forward_cv") `
        --target "EDV,lv" `
        --invert-param "a,v" `
        --quick `
        --skip-b `
        --jobs $Jobs

    Invoke-LoggedNative $Python scripts/exp_revision_realdata.py `
        --data $FourChamber `
        --out (Join-Path $ResultRoot "inverse_82") `
        --target "EDV,lv" `
        --invert-param "a,v" `
        --restarts 0 `
        --skip-a `
        --jobs 1

    Invoke-LoggedNative $Python scripts/train_physics_informed_fourchamber_surrogate.py `
        --source $DataRoot `
        --outdir (Join-Path $ResultRoot "model3_fivefold") `
        --mode both `
        --all-folds `
        --folds 5 `
        --epochs 300 `
        --warmup-epochs 40 `
        --ramp-epochs 80 `
        --lambda-physics 0.10 `
        --patience 60 `
        --seed 7 `
        --device cpu
}

if ($Mode -eq "full-revision") {
    Invoke-LoggedNative $Python scripts/exp_revision_realdata.py `
        --data $FourChamber `
        --out (Join-Path $ResultRoot "revision_full") `
        --target "EDV,lv" `
        --invert-param "a,v" `
        --restarts 3 `
        --repeats 3 `
        --jobs $Jobs

    Invoke-LoggedNative $Python scripts/train_physics_informed_fourchamber_surrogate.py `
        --source $DataRoot `
        --outdir (Join-Path $ResultRoot "model3_fivefold_full") `
        --mode both `
        --all-folds `
        --folds 5 `
        --epochs 1200 `
        --warmup-epochs 150 `
        --ramp-epochs 250 `
        --lambda-physics 0.10 `
        --patience 150 `
        --seed 7 `
        --device auto
}

Invoke-LoggedNative $Python -m pip freeze | Out-File -Encoding utf8 (Join-Path $ResultRoot "requirements_freeze.txt")
Write-Host "Completed mode '$Mode'. Results: $ResultRoot"
