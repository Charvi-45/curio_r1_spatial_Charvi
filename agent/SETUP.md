# Track 3 agent setup

## Tools

The recorded environment used Windows, PowerShell, Python 3.10.10 and the Codex terminal interface (CLI 0.180.0). The main sessions report `gpt-6.3-astra`. Six auxiliary sessions report `codex-auto-review`. Model identifiers describe the recorded sessions and are not dependencies of the spatial model.

Editing and commands were performed through the Codex terminal tools. A separate editor or editor extensions could not be verified from the records. None are required to reproduce the tests.

## Recreate from the repository root

Install Python 3.10.10 with the Windows Python launcher. In a new PowerShell terminal at the root of the clone, use these commands. Using the environment's Python executable directly avoids PowerShell activation policy changes.

```powershell
py -3.10 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py --version
& $py -m pip install -r requirements.txt
& $py -m pip check
Set-Location round1/track3_spatial
& $py starter/run_demos.py
& $py tests/run_tests.py
& $py tests/compute_metrics.py
& $py tests/compute_metrics.py ablation
& $py tests/compute_metrics.py failures
```

Expected results are eight successful demos, 75 starter tests and 15 evaluation tests. Nine scenario traces illustrate limitations of the default matcher. The [test guide](../round1/track3_spatial/tests/README.md) describes how to read them.

## Instructions and configuration

| Source | Role |
|---|---|
| [AGENTS.md](../AGENTS.md) | Project scope, approval, evidence preservation, testing and Git restrictions |
| [Recruitment brief](../docs/Curio_Recruitment_Tasks.pdf) and [contract](../docs/interface_contract.md) | Required demonstrations, API and evidence |
| [Requirements](../requirements.txt) | Exact direct Python dependencies |
| Local Codex home, `config.toml` | Machine-specific terminal settings, project trust and Windows sandbox. The local account path and private configuration are excluded. |

Start the coding agent in `round1` with project instructions at the repository root. The working sessions used restricted writes with approval for out-of-workspace changes. Authentication, local account data and service-managed internal settings are excluded from this repository.

## Logs

The [manifest](logs/curio_manifest.json) identifies five main and six auxiliary sessions. The JSONL files contain timestamped public chat events. Files ending in `_failed.jsonl` preserve failed execution records. The active conversation was captured through the export time. Original local files are preserved separately. Personal or sensitive fields in the copies use `[REDACTED]`.

[Manual replays](../round1/track3_spatial/tests/recordings/) contain robot actions and sensor frames. They serve a different purpose from the coding-agent transcripts.

## Screen recording

A public or reviewer-accessible link is still pending. See the [recording outline](RECORDING.md).
