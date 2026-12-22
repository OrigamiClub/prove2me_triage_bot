# prove2me-triage-bot

Triages issues in the public [prove2me/prove2me_feedback](https://github.com/prove2me/prove2me_feedback) repo and forwards the actionable ones to the developer tracker (`shuzechen/Prove2me`).

## What it does

Each run (every 30 min via GitHub Actions, or manually) looks at every **open** feedback issue:

| Situation | Bot action |
|---|---|
| New issue | LLM classifies it as `accept` / `needs_info` / `duplicate` / `invalid` (plus category, priority, confidence). Duplicate candidates come from a TF-IDF shortlist of feedback + dev issues. |
| `accept` | Opens a cleaned-up issue in the dev repo (labelled `from-feedback`, links back), comments "forwarded to the developers", labels `triage: forwarded` + category. |
| `needs_info` | Comments with a concrete list of what's missing, labels `triage: needs-info`. Re-triaged automatically when the reporter replies or edits the issue. |
| `duplicate` | Comments pointing to the original; if the original was forwarded, adds the new report's details as a comment on the dev issue. Labels `duplicate` (closing optional). |
| `invalid` | Polite comment, labels `invalid` (closing optional). |
| Confidence < `MIN_CONFIDENCE` | Only labels `triage: needs-human`; nothing posted. Remove the label to let the bot retry. |
| Forwarded issue gets new comments | Relays them to the dev issue. |
| Dev issue closed | Tells the reporter it was resolved / not planned, labels `triage: resolved` (closing optional). |

The private dev tracker is never linked or numbered in public comments (including hidden state). Add `triage: skip` to any feedback issue to make the bot ignore it.

State is stored in hidden `<!-- prove2me-triage-bot {...} -->` markers in the bot's own comments and dev issue bodies, so runs are idempotent and need no database.

## Setup

1. **Tokens** — fine-grained PATs are limited to one owner, so use two repo secrets: `FEEDBACK_GITHUB_TOKEN` (*Issues: read & write* on `prove2me/prove2me_feedback`) and `DEV_GITHUB_TOKEN` (*Issues: read & write* on `shuzechen/Prove2me`). A single classic PAT can go in `TRIAGE_GITHUB_TOKEN` instead. Comments appear as the token's owner, so a dedicated bot account is recommended. Only comments by that account are trusted as bot state; if it's a GitHub App token, set repo variable `BOT_LOGIN` (e.g. `my-app[bot]`).
2. **LLM key** — repo secret `ANTHROPIC_API_KEY` (default) or `OPENAI_API_KEY` with repo variable `LLM_PROVIDER=openai`. Optional `LLM_MODEL`.
3. **Go live** — runs are dry-run by default (report in the Actions job summary, nothing posted). Review a dry run, then set repo variable `DRY_RUN=false`, or trigger the workflow manually with `live` checked.

Optional repo variables: `CLOSE_DUPLICATES`, `CLOSE_INVALID`, `CLOSE_WHEN_RESOLVED` (default `false`), `MIN_CONFIDENCE` (`0.6`), `MAX_ISSUES_PER_RUN` (`30`), `FEEDBACK_REPO`, `DEV_REPO`. `FEEDBACK_GITHUB_TOKEN` / `DEV_GITHUB_TOKEN` env vars can be used instead of one shared token.

## Local use

```bash
pip install -e ".[dev]"
export GITHUB_TOKEN=... ANTHROPIC_API_KEY=...
python -m prove2me_triage                 # dry run, writes triage-report.md
python -m prove2me_triage --issue 24      # one issue
python -m prove2me_triage --live          # actually post
pytest -q
```

The classification prompt and policy live in `prove2me_triage/triage.py`; reply wording lives in `prove2me_triage/bot.py`.
