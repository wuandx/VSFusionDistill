$ErrorActionPreference = 'Stop'
$workflow = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Push-Location -LiteralPath $workflow
try {
    $folder = 'DataSet/reviews/sonar-human-pseudo-kd'
    foreach ($name in 'R1-final.json','R2-final.json') {
        if (!(Test-Path -LiteralPath "$folder/$name")) { throw "Missing $folder/$name" }
    }
    & wsl.exe -d Ubuntu-22.04 -- /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B experiment/archive/sonar-human-pseudo-kd/score.py --r1 "$folder/R1-final.json" --r2 "$folder/R2-final.json"
    if ($LASTEXITCODE -ne 0) { throw "Scoring exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}

