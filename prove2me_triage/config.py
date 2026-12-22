import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    feedback_repo: str
    dev_repo: str
    feedback_token: str | None
    dev_token: str | None
    llm_provider: str
    llm_model: str
    llm_api_key: str | None
    dry_run: bool
    close_duplicates: bool
    close_invalid: bool
    close_when_resolved: bool
    min_confidence: float
    max_issues_per_run: int
    bot_login: str | None = None

    @classmethod
    def from_env(cls) -> "Config":
        provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
        default_model = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4.1"}.get(provider, "")
        key_env = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider, "LLM_API_KEY")
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        return cls(
            feedback_repo=os.environ.get("FEEDBACK_REPO", "prove2me/prove2me_feedback"),
            dev_repo=os.environ.get("DEV_REPO", "shuzechen/Prove2me"),
            feedback_token=os.environ.get("FEEDBACK_GITHUB_TOKEN") or token,
            dev_token=os.environ.get("DEV_GITHUB_TOKEN") or token,
            llm_provider=provider,
            llm_model=os.environ.get("LLM_MODEL") or default_model,
            llm_api_key=os.environ.get(key_env) or os.environ.get("LLM_API_KEY"),
            dry_run=_bool("DRY_RUN", True),
            close_duplicates=_bool("CLOSE_DUPLICATES", False),
            close_invalid=_bool("CLOSE_INVALID", False),
            close_when_resolved=_bool("CLOSE_WHEN_RESOLVED", False),
            min_confidence=float(os.environ.get("MIN_CONFIDENCE", "0.6")),
            max_issues_per_run=int(os.environ.get("MAX_ISSUES_PER_RUN", "30")),
            bot_login=os.environ.get("BOT_LOGIN") or None,
        )
