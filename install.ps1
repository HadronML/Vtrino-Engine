# Vtrino-Engine Windows one-line installer (PowerShell CLI backed by WSL2 CUDA)
#
# Usage (PowerShell):
#   irm https://raw.githubusercontent.com/HadronML/Vtrino-Engine/main/install.ps1 | iex
#
# Optional environment variables:
#   $env:VTRINO_WSL_DISTRO      Target WSL2 distro name (default: default Linux distro)
#   $env:VTRINO_EXTRA           Backend extra override inside WSL2 (cuda | cpu)
#   $env:VTRINO_REF             Git branch or tag (default: main)
#   $env:VTRINO_REPO_URL        Git repository URL override
#   $env:VTRINO_BIN_DIR         Windows bin directory for vtrino.cmd (default: %LOCALAPPDATA%\Vtrino\bin)
#   $env:VTRINO_AUTO_WSLCONFIG  Set to "1" to auto-update %USERPROFILE%\.wslconfig without prompting

$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'

try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # Non-fatal on non-interactive hosts.
}

function Write-Info {
    param([string]$Message)
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Warn {
    param([string]$Message)
    Write-Host "WARNING: $Message" -ForegroundColor Yellow
}

function Fail-Install {
    param([string]$Message)
    throw [System.InvalidOperationException]::new($Message)
}

function Invoke-WslCapture {
    param([string[]]$Arguments)
    # In Windows PowerShell 5.1, $ErrorActionPreference='Stop' turns any stderr output
    # from a native command (even with 2>$null) into a terminating NativeCommandError.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = & wsl.exe @Arguments 2>&1
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    $lines = @()
    foreach ($item in @($raw)) {
        if ($null -eq $item) { continue }
        $text = ($item.ToString() -replace "`0", '').Trim()
        if ($text) { $lines += $text }
    }
    return @{ ExitCode = $code; Lines = $lines }
}

function Get-WslDistros {
    $res = Invoke-WslCapture -Arguments @('-l', '-q')
    if ($res.ExitCode -ne 0 -or $res.Lines.Count -eq 0) {
        return @()
    }
    $ignored = @('docker-desktop', 'docker-desktop-data', 'rancher-desktop', 'rancher-desktop-data')
    $list = @()
    foreach ($clean in $res.Lines) {
        $lower = $clean.ToLowerInvariant()
        if ($ignored -contains $lower) { continue }
        if ($lower.StartsWith('podman-machine')) { continue }
        $list += $clean
    }
    return $list
}

function Update-WslConfigMemory {
    param([int]$MemoryGb)
    $cfgPath = Join-Path $env:USERPROFILE '.wslconfig'
    $memLine = "memory=${MemoryGb}GB"

    if (Test-Path $cfgPath) {
        Copy-Item -Path $cfgPath -Destination "${cfgPath}.bak" -Force
        $lines = Get-Content -Path $cfgPath -ErrorAction SilentlyContinue
        if ($null -eq $lines) { $lines = @() }

        $out = New-Object System.Collections.Generic.List[string]
        $inWsl2 = $false
        $sawWsl2 = $false
        $replaced = $false

        foreach ($line in $lines) {
            if ($line -match '^\s*\[([^\]]+)\]\s*$') {
                if ($inWsl2 -and -not $replaced) {
                    $out.Add($memLine)
                    $replaced = $true
                }
                $section = $Matches[1].Trim().ToLowerInvariant()
                $inWsl2 = ($section -eq 'wsl2')
                if ($inWsl2) { $sawWsl2 = $true }
                $out.Add($line)
                continue
            }
            if ($inWsl2 -and $line -match '^\s*memory\s*=') {
                if (-not $replaced) {
                    $out.Add($memLine)
                    $replaced = $true
                }
                continue
            }
            $out.Add($line)
        }
        if ($inWsl2 -and -not $replaced) {
            $out.Add($memLine)
            $replaced = $true
        }
        if (-not $sawWsl2) {
            if ($out.Count -gt 0 -and $out[$out.Count - 1] -ne '') {
                $out.Add('')
            }
            $out.Add('[wsl2]')
            $out.Add($memLine)
        }
        Set-Content -Path $cfgPath -Value $out -Encoding ASCII
    } else {
        Set-Content -Path $cfgPath -Value @('[wsl2]', $memLine) -Encoding ASCII
    }
}

function Install-VtrinoWindows {
    $ref = if ($env:VTRINO_REF) { $env:VTRINO_REF } else { 'main' }
    $binDir = if ($env:VTRINO_BIN_DIR) { $env:VTRINO_BIN_DIR } else { Join-Path $env:LOCALAPPDATA 'Vtrino\bin' }

    # 1. Verify WSL2 is available and pick a Linux distro.
    $wslCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if (-not $wslCmd) {
        Write-Host ""
        Write-Host "WSL2 is required to run Vtrino-Engine's CUDA backend on Windows." -ForegroundColor Yellow
        Write-Host "Install WSL2 + Ubuntu in an Administrator PowerShell, restart Windows, then re-run this installer:"
        Write-Host "  wsl --install -d Ubuntu"
        Write-Host ""
        Fail-Install "wsl.exe was not found."
    }

    $statusRes = Invoke-WslCapture -Arguments @('--status')
    $distros = @(Get-WslDistros)
    if ($distros.Count -eq 0) {
        if ($statusRes.ExitCode -ne 0) {
            Write-Host ""
            Write-Host "WSL2 is not set up on this Windows machine yet." -ForegroundColor Yellow
            Write-Host "Open an Administrator PowerShell, run the command below, restart Windows if prompted, then re-run this installer:"
            Write-Host "  wsl --install -d Ubuntu"
            Write-Host ""
            Fail-Install "WSL2 is not enabled yet."
        }
        Write-Info "WSL2 is ready, but no Linux distribution is installed yet. Installing Ubuntu automatically..."
        $prevAuto = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & wsl.exe --install -d Ubuntu --no-launch
            $ubCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevAuto
        }
        if ($ubCode -ne 0) {
            Write-Host ""
            Write-Host "Automatic Ubuntu installation failed. Run manually, then re-run this installer:" -ForegroundColor Yellow
            Write-Host "  wsl --install -d Ubuntu"
            Write-Host ""
            Fail-Install "Failed to install Ubuntu in WSL2 (exit code $ubCode)."
        }
        $distros = @(Get-WslDistros)
        if ($distros.Count -eq 0) {
            Fail-Install "Ubuntu was installed, but no WSL2 distribution was reported by wsl.exe -l -q."
        }
    }

    if ($env:VTRINO_WSL_DISTRO) {
        if ($distros -notcontains $env:VTRINO_WSL_DISTRO) {
            Fail-Install "Requested VTRINO_WSL_DISTRO='$($env:VTRINO_WSL_DISTRO)' not found. Installed: $($distros -join ', ')"
        }
        $distro = $env:VTRINO_WSL_DISTRO
    } else {
        $distro = $distros[0]
    }
    Write-Info "Using WSL2 distribution: $distro"

    $kernelRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'uname', '-r')
    $kernel = ($kernelRes.Lines -join ' ').Trim()
    if ($kernelRes.ExitCode -ne 0 -or -not $kernel) {
        Fail-Install "Failed to start WSL2 distro '$distro'. Run 'wsl -d $distro' manually to complete first-time setup."
    }
    if ($kernel -notmatch 'WSL2|microsoft-standard') {
        Fail-Install "Distro '$distro' appears to be WSL1 (kernel: $kernel). Upgrade with: wsl --set-version $distro 2"
    }

    # 2. Check host RAM vs WSL2 memory limit (.wslconfig).
    $hostRamBytes = 0
    try {
        $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
        $hostRamBytes = [int64]$cs.TotalPhysicalMemory
    } catch {
        $hostRamBytes = 0
    }
    $hostRamGib = if ($hostRamBytes -gt 0) { [math]::Floor($hostRamBytes / 1GB) } else { 0 }

    $memRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'awk', '/^MemTotal:/ {print $2}', '/proc/meminfo')
    $wslMemKbStr = if ($memRes.Lines.Count -gt 0) { $memRes.Lines[$memRes.Lines.Count - 1] } else { '' }
    $wslRamGib = 0
    if ($wslMemKbStr -match '^\d+$') {
        $wslRamGib = [math]::Round(([double]$wslMemKbStr) / 1048576.0, 1)
    }

    if ($hostRamGib -ge 30 -and $wslRamGib -gt 0 -and $wslRamGib -lt 24) {
        $recommendedGb = [int][math]::Min($hostRamGib - 4, [math]::Floor($hostRamGib * 0.85))
        if ($recommendedGb -lt 26) { $recommendedGb = 26 }
        Write-Warn "WSL2 currently has ${wslRamGib} GiB RAM (host has ${hostRamGib} GiB; WSL2 defaults to 50%)."
        Write-Warn "Vtrino-V1-Flash needs ~26+ GB RAM inside WSL2."

        $applyCfg = $false
        if ($env:VTRINO_AUTO_WSLCONFIG -eq '1') {
            $applyCfg = $true
        } else {
            try {
                $ans = Read-Host "Set memory=${recommendedGb}GB in %USERPROFILE%\.wslconfig and restart WSL2 now? [Y/n]"
                if (-not $ans -or $ans.Trim().ToLowerInvariant() -eq 'y' -or $ans.Trim().ToLowerInvariant() -eq 'yes') {
                    $applyCfg = $true
                }
            } catch {
                $applyCfg = $false
            }
        }

        if ($applyCfg) {
            Write-Info "Updating %USERPROFILE%\.wslconfig (memory=${recommendedGb}GB) and restarting WSL2..."
            Update-WslConfigMemory -MemoryGb $recommendedGb
            $null = Invoke-WslCapture -Arguments @('--shutdown')
            Start-Sleep -Seconds 2
            $newMemRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'awk', '/^MemTotal:/ {print $2}', '/proc/meminfo')
            $newMemKbStr = if ($newMemRes.Lines.Count -gt 0) { $newMemRes.Lines[$newMemRes.Lines.Count - 1] } else { '' }
            if ($newMemKbStr -match '^\d+$') {
                $newWslGib = [math]::Round(([double]$newMemKbStr) / 1048576.0, 1)
                Write-Info "WSL2 memory is now ${newWslGib} GiB."
            }
        } else {
            Write-Warn "Skipped .wslconfig update. Add these lines to %USERPROFILE%\.wslconfig and run 'wsl --shutdown' before running Vtrino:"
            Write-Host "  [wsl2]"
            Write-Host "  memory=${recommendedGb}GB"
        }
    } elseif ($hostRamGib -gt 0 -and $hostRamGib -lt 30) {
        Write-Warn "Detected ${hostRamGib} GiB system RAM (32 GB+ recommended for Vtrino-V1-Flash)."
    }

    # 3. Check NVIDIA GPU visibility in WSL2 (unless cpu extra explicitly requested).
    if ($env:VTRINO_EXTRA -ne 'cpu') {
        $gpuRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'sh', '-c', 'command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1')
        if ($gpuRes.ExitCode -ne 0) {
            Write-Warn "NVIDIA GPU was not detected inside WSL2 ($distro)."
            Write-Warn "Install or update the Windows NVIDIA driver (do NOT install a Linux GPU driver inside WSL2)."
            Write-Warn "Or set `$env:VTRINO_EXTRA='cpu' to install CLI/toy mode without a GPU."
        }
    }

    # 4. Run install.sh inside WSL2.
    $installUrl = if ($env:VTRINO_INSTALL_SH_URL) {
        $env:VTRINO_INSTALL_SH_URL
    } else {
        "https://raw.githubusercontent.com/HadronML/Vtrino-Engine/$ref/install.sh"
    }
    $envPrefix = "VTRINO_REF='$ref'"
    if ($env:VTRINO_EXTRA) {
        $envPrefix = "$envPrefix VTRINO_EXTRA='$($env:VTRINO_EXTRA)'"
    }
    if ($env:VTRINO_REPO_URL) {
        $envPrefix = "$envPrefix VTRINO_REPO_URL='$($env:VTRINO_REPO_URL)'"
    }

    Write-Info "Installing Vtrino-Engine inside WSL2 ($distro)..."
    if ($installUrl.StartsWith('/')) {
        $wslInstallCmd = "$envPrefix sh '$installUrl'"
    } else {
        $wslInstallCmd = "if command -v curl >/dev/null 2>&1; then curl -fsSL '$installUrl' | $envPrefix sh; " +
            "elif command -v wget >/dev/null 2>&1; then wget -qO- '$installUrl' | $envPrefix sh; " +
            "else echo 'ERROR: install curl or wget inside WSL2 (sudo apt update && sudo apt install -y curl)' >&2; exit 1; fi"
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & wsl.exe -d $distro -- sh -c $wslInstallCmd
        $wslInstallCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($wslInstallCode -ne 0) {
        Fail-Install "Installation inside WSL2 failed (exit code $wslInstallCode)."
    }

    $userRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'whoami')
    $wslUser = if ($userRes.Lines.Count -gt 0) { $userRes.Lines[$userRes.Lines.Count - 1] } else { '' }
    $pathRes = Invoke-WslCapture -Arguments @('-d', $distro, '--', 'sh', '-c', 'printf "%s" "$HOME/.local/bin/vtrino"')
    $wslVtrinoPath = if ($pathRes.Lines.Count -gt 0) { $pathRes.Lines[$pathRes.Lines.Count - 1] } else { '' }
    if ($pathRes.ExitCode -ne 0 -or -not $wslVtrinoPath) {
        Fail-Install "Could not resolve ~/.local/bin/vtrino inside WSL2."
    }

    # 5. Create Windows vtrino.cmd shim and add to User PATH.
    # Note: wsl.exe treats literal quotes around `-d "Ubuntu"` as part of the distro name on Windows 11,
    # so only quote values if they actually contain whitespace.
    New-Item -ItemType Directory -Path $binDir -Force | Out-Null
    $shimPath = Join-Path $binDir 'vtrino.cmd'
    $distroArg = if ($distro -match '\s') { "`"$distro`"" } else { $distro }
    $userFlag = if ($wslUser) {
        $uArg = if ($wslUser -match '\s') { "`"$wslUser`"" } else { $wslUser }
        " -u $uArg"
    } else { '' }
    $binArg = if ($wslVtrinoPath -match '\s') { "`"$wslVtrinoPath`"" } else { $wslVtrinoPath }
    $shimLines = @(
        '@echo off',
        'setlocal',
        'chcp 65001 >nul 2>&1',
        'set WSL_UTF8=1',
        "wsl.exe -d $distroArg$userFlag -- $binArg %*",
        'exit /b %ERRORLEVEL%'
    )
    Set-Content -Path $shimPath -Value $shimLines -Encoding ASCII
    Write-Info "Installed Windows CLI shim -> $shimPath"

    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = if ($userPath) { $userPath.Split(';') | Where-Object { $_ -ne '' } } else { @() }
    $alreadyInPath = $false
    foreach ($p in $parts) {
        if ($p.TrimEnd('\').ToLowerInvariant() -eq $binDir.TrimEnd('\').ToLowerInvariant()) {
            $alreadyInPath = $true
            break
        }
    }
    if (-not $alreadyInPath) {
        $newUserPath = if ($userPath) { "$binDir;$userPath" } else { $binDir }
        [Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
        Write-Info "Added $binDir to your User PATH."
    }
    if (-not ($env:Path -like "*$binDir*")) {
        $env:Path = "$binDir;$env:Path"
    }

    Write-Host ""
    Write-Host "Vtrino-Engine is installed for PowerShell (backed by WSL2: $distro)!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps (run directly in PowerShell):"
    Write-Host "  vtrino check   # verify GPU, RAM, disk space & optimal settings"
    Write-Host "  vtrino chat    # interactive terminal chat"
    Write-Host "  vtrino run     # start local API server (reachable at http://127.0.0.1:18085 from Windows apps)"
    Write-Host ""
    Write-Host "Note: Model weights are stored inside WSL2 Linux storage (~/.cache/vtrino/Vtrino-V1-Flash) for full NVMe speed."
    Write-Host "To update later, re-run this installer."
    Write-Host "To uninstall:"
    Write-Host "  Remove-Item -Recurse -Force `"$binDir`""
    Write-Host "  wsl.exe -d $distroArg$userFlag -- sh -c 'rm -rf ~/.local/share/vtrino-engine ~/.local/bin/vtrino'"
}

try {
    Install-VtrinoWindows
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    $global:LASTEXITCODE = 1
    if ($PSCommandPath) {
        exit 1
    }
}
