$ErrorActionPreference = 'Stop'
$sourcePath = Join-Path $PSScriptRoot 'kaggle_embed_setup.py'
$outputPath = Join-Path (Split-Path $PSScriptRoot -Parent) 'notebooks\kaggle_embed_setup.ipynb'
$lines = Get-Content -LiteralPath $sourcePath
$cells = [System.Collections.Generic.List[object]]::new()
$buffer = [System.Collections.Generic.List[string]]::new()
$cellType = 'code'

function Add-Cell {
    param([System.Collections.Generic.List[string]]$Content, [string]$Type)
    if ($Content.Count -eq 0) { return }
    $src = @($Content | ForEach-Object { "$_`n" })
    if ($Type -eq 'markdown') {
        $src = @($Content | ForEach-Object {
            $line = $_ -replace '^# ?', ''
            "$line`n"
        })
    }
    $cells.Add([ordered]@{
        cell_type = $Type
        execution_count = $null
        metadata = [ordered]@{}
        outputs = @()
        source = $src
    })
}

foreach ($line in $lines) {
    if ($line -match '^# %% \[markdown\]') {
        Add-Cell $buffer $cellType
        $buffer = [System.Collections.Generic.List[string]]::new()
        $cellType = 'markdown'
        continue
    }
    if ($line -match '^# %%') {
        Add-Cell $buffer $cellType
        $buffer = [System.Collections.Generic.List[string]]::new()
        $cellType = 'code'
        continue
    }
    $buffer.Add($line)
}
Add-Cell $buffer $cellType

$notebook = [ordered]@{
    cells = @($cells)
    metadata = [ordered]@{
        kernelspec = [ordered]@{display_name='Python 3'; language='python'; name='python3'}
        language_info = [ordered]@{name='python'; version='3.x'}
    }
    nbformat = 4
    nbformat_minor = 5
}
$notebook | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $outputPath -Encoding utf8
Write-Output ("Wrote {0} cells to {1}" -f $cells.Count, $outputPath)
