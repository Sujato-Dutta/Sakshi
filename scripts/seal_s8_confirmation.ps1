# Prepare an independent S8 confirmation roster. This entry point only writes the seal.
[CmdletBinding()]
param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '../results/s8/confirmation'),
    [string]$DevelopmentManifest = (Join-Path $PSScriptRoot '../results/s8/development/manifest.json')
)

$ErrorActionPreference = 'Stop'
$destination = [IO.Path]::GetFullPath($OutputDirectory)
$development = Get-Content -Raw -LiteralPath $DevelopmentManifest | ConvertFrom-Json
if ($development.stage -ne 'development' -or (Test-Path -LiteralPath $destination)) {
    throw 'Use a complete development protocol and a fresh confirmation directory.'
}
$seen = [Collections.Generic.HashSet[long]]::new()
foreach ($bank in $development.seeds) {
    foreach ($seed in $bank) { [void]$seen.Add([long]$seed) }
}
$random = [Security.Cryptography.RandomNumberGenerator]::Create()
$hasher = [Security.Cryptography.SHA256]::Create()
try {
    $families = [ordered]@{}
    foreach ($name in @('instructions', 'classification', 'algorithms')) {
        $families[$name] = @(for ($index = 0; $index -lt 24; $index++) {
            do {
                $bytes = [byte[]]::new(8)
                $random.GetBytes($bytes)
                $seed = [BitConverter]::ToInt64($bytes, 0) -band [long]::MaxValue
            } until ($seen.Add($seed))
            $seed.ToString([Globalization.CultureInfo]::InvariantCulture)
        })
    }
    $privateRoster = ConvertTo-Json -Compress -InputObject $families
    $protected = ConvertTo-SecureString -String $privateRoster -AsPlainText -Force
    $digest = [BitConverter]::ToString(
        $hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($privateRoster))).Replace('-', '').ToLowerInvariant()
    $manifest = [ordered]@{
        stage = 'S8 independent confirmation'
        status = 'sealed and unscored'
        commitment_sha256 = $digest
        format = 'UTF-8 compact JSON mapping domain to 24 decimal seed strings'
        seal = 'Windows DPAPI current-user scope'
        seeds_per_domain = 24
        total_seeds = 72
        disjoint_from_all_s8_development_seed_lists = $true
        development_manifest_sha256 = (Get-FileHash -LiteralPath $DevelopmentManifest).Hash.ToLowerInvariant()
        source_sha256 = $development.source_sha256
        edit_checkpoints = @(0, 5, 10, 20, 30)
        match = 'Pair G_full and E_frozen_editor on each recipient with common initial learner, draws and budget.'
        primary = 'Generation-30 recursive advantage over frozen initial editor, with generation-0 change and paired seed intervals.'
        confirmation_reader = 'Custodian only. Development runner does not accept the roster file.'
        scope = 'CPU protocol reproducibility confirmation. The prior S1 sealed bank is independent.'
    }
    [void][IO.Directory]::CreateDirectory($destination)
    ConvertFrom-SecureString -SecureString $protected |
        Set-Content -LiteralPath (Join-Path $destination 'roster.dpapi') -Encoding ASCII
    ConvertTo-Json -Depth 8 -InputObject $manifest |
        Set-Content -LiteralPath (Join-Path $destination 'manifest.json') -Encoding UTF8
    Write-Output "Sealed S8 confirmation roster. Commitment $digest"
} finally {
    $random.Dispose()
    $hasher.Dispose()
}
