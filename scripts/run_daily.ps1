<#
 AQP local scheduler entry point.   Usage: run_daily.ps1 -Job daily|research|api

 daily     weekdays after the close: incremental ingest, then one rebalance per ACTIVE strategy.
 research  weekly: agentic factor research cycle; saves DRAFT strategies only.
 api       serves the HTTP API on 127.0.0.1:8000 (no authentication; keep it loopback-only).

 Safety: this script never approves, rejects or submits an order and never activates a strategy.
 Rebalances stop at a PENDING_APPROVAL batch; a human approves it with
   aqp orders approve <batch_id> --approver human:<id>
#>
param([Parameter(Mandatory)][ValidateSet('daily', 'research', 'api')][string]$Job)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Aqp = Join-Path $Root '.venv\Scripts\aqp.exe'
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$LogDir = Join-Path $Root 'var\logs'
New-Item -ItemType Directory -Force $LogDir | Out-Null
$Log = Join-Path $LogDir ("{0}_{1}.log" -f $Job, (Get-Date -Format 'yyyyMMdd'))
$IngestStart = '2018-01-01'   # incremental after the first run; only missing days are fetched

function Say($m) { Add-Content -Path $Log -Value "$((Get-Date).ToString('s')) $m" -Encoding utf8 }

# Run a native command with stdout+stderr appended to the log by cmd.exe (no PowerShell
# stream wrapping, no encoding mixups); returns the exit code.
function Run($label, [string]$exe, [string]$cmdArgs) {
    Say "== $label"
    cmd.exe /c "`"$exe`" $cmdArgs >> `"$Log`" 2>&1"
    $code = $LASTEXITCODE
    Say "== $label exit=$code"
    return $code
}

Get-ChildItem $LogDir -Filter *.log | Where-Object LastWriteTime -lt (Get-Date).AddDays(-30) | Remove-Item -Force

switch ($Job) {
    'api' { exit (Run 'api' $Aqp 'api --host 127.0.0.1 --port 8000') }
    'research' {
        Run 'db init' $Aqp 'db init' | Out-Null
        exit (Run 'research' $Aqp 'research')
    }
    'daily' {
        Run 'db init' $Aqp 'db init' | Out-Null
        $rc = Run 'ingest' $Aqp "ingest --start $IngestStart"
        if ($rc -ne 0) { Say 'ingest failed; skipping rebalance (stale data must not drive orders)'; exit $rc }

        # apply fills from previously approved batches now that the new session's bar is ingested
        Run 'reconcile' $Aqp 'orders reconcile' | Out-Null

        $state = & $Py (Join-Path $PSScriptRoot 'daily_plan.py') 2>$null
        $active = @($state | Where-Object { $_ -like 'ACTIVE *' } | ForEach-Object { $_.Substring(7) })
        $pending = @($state | Where-Object { $_ -like 'PENDING *' })
        if ($active.Count -eq 0) { Say 'no ACTIVE strategy; nothing to rebalance (activate one: aqp strategy activate NAME --approver human:<id>)'; exit 0 }
        $worst = 0
        foreach ($name in $active) {
            $open = $pending | Where-Object { $_ -like "PENDING $name *" }
            if ($open) { Say "skip ${name}: $($open | Select-Object -First 1) still awaits approval"; continue }
            $c = Run "rebalance $name" $Aqp "rebalance --strategy $name"
            if ($c -ne 0) { $worst = $c }
        }
        exit $worst
    }
}
