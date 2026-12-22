import argparse
import logging
import os
import sys

from .bot import Bot
from .config import Config
from .github import GitHub
from .llm import LLM


def main() -> int:
    p = argparse.ArgumentParser(description="Triage Prove2Me feedback issues")
    p.add_argument("--issue", type=int, action="append", help="Only process this feedback issue number (repeatable)")
    p.add_argument("--live", action="store_true", help="Actually post (overrides DRY_RUN)")
    p.add_argument("--report", default="triage-report.md", help="Where to write the markdown report")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = Config.from_env()
    if args.live:
        cfg.dry_run = False
    llm = LLM(cfg.llm_provider, cfg.llm_model, cfg.llm_api_key) if cfg.llm_api_key else None
    if llm is None:
        logging.warning("No LLM API key set; issues will be listed but not classified.")
    bot = Bot(cfg, GitHub(cfg.feedback_token), GitHub(cfg.dev_token), llm)
    bot.run(only=args.issue)
    report = bot.report()
    print(report)
    with open(args.report, "w") as f:
        f.write(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(report + "\n")
    return 1 if any(e.outcome == "error" for e in bot.entries) else 0


if __name__ == "__main__":
    sys.exit(main())
