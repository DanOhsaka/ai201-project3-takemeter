# Publish TakeMeter to GitHub (run after: gh auth login)
$ErrorActionPreference = "Stop"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

gh auth status
if ($LASTEXITCODE -ne 0) {
    Write-Host "Run: gh auth login"
    exit 1
}

$exists = gh repo view ai201-project3-takemeter 2>$null
if ($LASTEXITCODE -ne 0) {
    gh repo create ai201-project3-takemeter --public --source=. --remote=origin --description "TakeMeter: r/nba discourse quality classifier (AI201 Project 3)"
} else {
    git remote add origin "https://github.com/$(gh api user -q .login)/ai201-project3-takemeter.git" 2>$null
}

git push -u origin main
$url = gh repo view --json url -q .url
Write-Host "Published: $url"
