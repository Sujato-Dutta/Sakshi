# Create the final task seed roster in a separate evaluator-custodian process.
[CmdletBinding()]
param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '../results/s1/confirmation')
)

$ErrorActionPreference = 'Stop'
$custodianPath = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $custodianPath) {
    throw 'Choose a fresh directory. An existing final task roster is preserved.'
}
[IO.Directory]::CreateDirectory($custodianPath) | Out-Null
$random = [Security.Cryptography.RandomNumberGenerator]::Create()
$hashAlgorithm = [Security.Cryptography.SHA256]::Create()
try {
    $seen = [Collections.Generic.HashSet[long]]::new()
    $families = [ordered]@{}
    foreach ($family in @('operator', 'linear_classification', 'sinusoid_regression')) {
        $families[$family] = @(for ($index = 0; $index -lt 24; $index++) {
            do {
                $bytes = [byte[]]::new(8)
                $random.GetBytes($bytes)
                $seed = [BitConverter]::ToInt64($bytes, 0) -band [long]::MaxValue
            } until ($seen.Add($seed))
            $seed.ToString([Globalization.CultureInfo]::InvariantCulture)
        })
    }
    $privateRoster = ConvertTo-Json -Compress -InputObject $families
    $commitment = [BitConverter]::ToString(
        $hashAlgorithm.ComputeHash([Text.Encoding]::UTF8.GetBytes($privateRoster))).Replace('-', '').ToLowerInvariant()
    $protected = ConvertTo-SecureString -String $privateRoster -AsPlainText -Force
    ConvertFrom-SecureString -SecureString $protected |
        Set-Content -LiteralPath (Join-Path $custodianPath 'roster.dpapi') -Encoding ASCII
    $manifest = [ordered]@{
        commitment_sha256 = $commitment
        format = 'UTF-8 compact JSON mapping family to decimal task seed strings'
        seal = 'Windows DPAPI current-user scope'
        tasks_per_family = 24
        total_tasks = 72
        pilot_access = 'The pilot has no final-bank reader. No final task is scored during S1 feasibility.'
        task_generator_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath (
            Join-Path $PSScriptRoot '../src/sakshi/recursive/s1_tasks.py')).Hash.ToLowerInvariant()
    }
    ConvertTo-Json -InputObject $manifest |
        Set-Content -LiteralPath (Join-Path $custodianPath 'manifest.json') -Encoding UTF8
    Write-Output "Sealed 72 confirmation task seeds. Commitment $commitment"
} finally {
    $random.Dispose()
    $hashAlgorithm.Dispose()
}
