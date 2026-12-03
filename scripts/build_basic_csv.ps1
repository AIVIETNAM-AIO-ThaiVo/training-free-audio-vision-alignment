$ErrorActionPreference = 'Stop'

$dataDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'data'
$inputPath = Join-Path $dataDir 'anchor_sentences.csv'
$out = Join-Path $dataDir 'anchor_sentences_basic.csv'
$sourceRows = @(Import-Csv -LiteralPath $inputPath | Sort-Object {[int]$_.fit_order})
$textInfo = (Get-Culture).TextInfo
$used = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

function Clean-Phrase([string]$value) {
    $x = $value -replace '^[Aa]n?\s+', ''
    $x = $x -replace '^[Tt]he\s+', ''
    $x = $x -replace '^is\s+', ''
    $x = $x -replace '[.,;:]+$', ''
    $x = $x -replace '\s+', ' '
    return $x.Trim()
}

function Title-Phrase([string]$value) {
    return $textInfo.ToTitleCase((Clean-Phrase $value).ToLowerInvariant())
}

$rows = [System.Collections.Generic.List[object]]::new()
$n = 0
foreach ($r in $sourceRows) {
    $n++
    $entity = Clean-Phrase $r.entity
    $action = Clean-Phrase $r.visual_action
    $sound = Clean-Phrase $r.acoustic_event
    $scene = Clean-Phrase $r.scene_context

    # Try several short label forms before adding a compact disambiguator.
    $candidates = @(
        "$entity $action",
        "$entity $sound",
        "$sound at $scene",
        "$entity at $scene",
        "$sound near $entity",
        "$action $entity",
        "$sound in $scene",
        "$scene $sound"
    )
    $phrase = $null
    for ($attempt=0; $attempt -lt $candidates.Count; $attempt++) {
        $candidate = Title-Phrase $candidates[$attempt]
        if ($used.Add($candidate)) { $phrase = $candidate; break }
    }
    if ($null -eq $phrase) {
        $phrase = Title-Phrase "$entity $action $r.semantic_family"
        if (-not $used.Add($phrase)) { $phrase = "$phrase Variant $n"; [void]$used.Add($phrase) }
    }

    $rows.Add([pscustomobject]@{
        anchor_id = ('B{0:D5}' -f $n)
        fit_order = $n
        anchor_set = if ($n -le 512) {'512'} elseif ($n -le 1024) {'512|1024'} elseif ($n -le 2048) {'512|1024|2048'} elseif ($n -le 5096) {'512|1024|2048|5096'} else {'10192'}
        language = 'en'
        text_en = $phrase
        source_anchor_id = $r.anchor_id
        source_anchor_block = $r.anchor_block
        semantic_family_id = $r.semantic_family_id
        semantic_family = $r.semantic_family
        visual_axes = $r.visual_axes
        audio_axes = $r.audio_axes
        scene_context = $r.scene_context
        entity = $r.entity
        visual_action = $r.visual_action
        acoustic_event = $r.acoustic_event
        prompt_style = 'basic_label_phrase'
        source_taxonomy = $r.source_taxonomy
        source_refs = $r.source_refs
        selection_policy = 'Short compositional label inspired by basic audio-visual class names; no benchmark caption intentionally copied.'
        fit_role = 'fit_and_validation_candidate'
        notes = 'Use text_en directly for both CLIP and CLAP text encoders; phrases are intentionally shorter than the descriptive version.'
    })
}

$rows | Export-Csv -LiteralPath $out -NoTypeInformation -Encoding utf8BOM
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $out).Hash
Write-Output ("Wrote {0} basic anchors to {1}" -f $rows.Count, $out)
Write-Output ("Unique phrases {0}; SHA256 {1}" -f $used.Count, $hash)
