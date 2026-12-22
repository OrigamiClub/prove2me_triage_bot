import logging
from dataclasses import dataclass, field

from . import state as st
from .config import Config
from .github import GitHub, GitHubError
from .llm import LLM
from .similarity import rank
from .triage import SCHEMA, SYSTEM, Decision, build_prompt

log = logging.getLogger(__name__)

LABELS = {
    "accepted": ("triage: forwarded", "0e8a16", "Forwarded to the Prove2Me developers"),
    "needs_info": ("triage: needs-info", "fbca04", "More detail needed before this can be worked on"),
    "duplicate": ("duplicate", "cfd3d7", "This issue or pull request already exists"),
    "invalid": ("invalid", "e4e669", "This doesn't seem right"),
    "needs_human": ("triage: needs-human", "d93f0b", "Bot was unsure; a maintainer should triage manually"),
    "resolved": ("triage: resolved", "5319e7", "Developers marked the forwarded issue as resolved"),
}
SKIP_LABELS = {"triage: skip", LABELS["needs_human"][0]}
FEEDBACK_CATEGORY_LABELS = {"bug": "bug", "feature": "enhancement", "api": "enhancement", "docs": "documentation", "question": "question"}
DEV_SOURCE_LABEL = ("from-feedback", "c5def5", "Forwarded from the public prove2me_feedback repo")
FOOTER = "<sub>🤖 Automated triage. A maintainer may revise this; reply here if something looks wrong.</sub>"
MAX_CANDIDATES = 12
MIN_SIMILARITY = 0.05


@dataclass
class Entry:
    number: int
    title: str
    outcome: str
    detail: str = ""
    actions: list[str] = field(default_factory=list)


class Bot:
    def __init__(self, cfg: Config, feedback_gh: GitHub, dev_gh: GitHub, llm: LLM | None):
        self.cfg, self.fb, self.dev, self.llm = cfg, feedback_gh, dev_gh, llm
        self.entries: list[Entry] = []
        self.warnings: list[str] = []
        self._dry_counter = 0
        self._ensured: set[tuple[str, str]] = set()
        # Only markers in comments authored by this login are trusted as bot state.
        self.bot_login = cfg.bot_login or feedback_gh.whoami()
        if not cfg.dry_run and not self.bot_login:
            raise RuntimeError("Cannot determine the bot's GitHub login; set BOT_LOGIN (e.g. 'my-app[bot]').")

    def _is_bot(self, c: dict) -> bool:
        return c["user"]["login"] == self.bot_login

    def _state_comments(self, comments: list[dict]) -> list[dict]:
        return [c for c in comments if self._is_bot(c) and st.has_marker(c.get("body"))]

    # ---------- write layer (no-ops in dry run) ----------
    def _act(self, entry: Entry, text: str) -> bool:
        entry.actions.append(("[dry-run] " if self.cfg.dry_run else "") + text)
        return not self.cfg.dry_run

    def _ensure_label(self, gh: GitHub, repo: str, spec: tuple[str, str, str]) -> None:
        if (repo, spec[0]) in self._ensured or self.cfg.dry_run:
            return
        gh.ensure_label(repo, *spec)
        self._ensured.add((repo, spec[0]))

    def _fb_comment(self, entry: Entry, number: int, body: str, state: dict) -> None:
        if self._act(entry, f"comment on feedback#{number}: {body.splitlines()[0][:120]}"):
            self.fb.create_comment(self.cfg.feedback_repo, number, f"{body}\n\n{FOOTER}\n{st.render(state)}")

    def _fb_label(self, entry: Entry, number: int, key: str, extra: list[str] = (), remove: list[str] = ()) -> None:
        names = [LABELS[key][0], *extra]
        if self._act(entry, f"label feedback#{number}: +{names} -{list(remove)}"):
            self._ensure_label(self.fb, self.cfg.feedback_repo, LABELS[key])
            self.fb.add_labels(self.cfg.feedback_repo, number, names)
            for r in remove:
                self.fb.remove_label(self.cfg.feedback_repo, number, LABELS[r][0])

    def _fb_close(self, entry: Entry, number: int, reason: str) -> None:
        if self._act(entry, f"close feedback#{number} ({reason})"):
            self.fb.close_issue(self.cfg.feedback_repo, number, reason)

    def _dev_comment(self, entry: Entry, number, body: str) -> None:
        if self._act(entry, f"comment on dev#{number}: {body.splitlines()[0][:120]}"):
            self.dev.create_comment(self.cfg.dev_repo, number, body)

    def _dev_create(self, entry: Entry, title: str, body: str, labels: list[str]):
        if self._act(entry, f"create dev issue: {title!r} labels={labels}"):
            self._ensure_label(self.dev, self.cfg.dev_repo, DEV_SOURCE_LABEL)
            return self.dev.create_issue(self.cfg.dev_repo, title, body, labels)["number"]
        self._dry_counter += 1
        return f"NEW{self._dry_counter}"

    def _save_state_silently(self, entry: Entry, comment: dict | None, state: dict) -> None:
        if comment and self._act(entry, f"update hidden state on comment {comment['id']}"):
            self.fb.update_comment(self.cfg.feedback_repo, comment["id"], st.replace(comment["body"], state))

    # ---------- main loop ----------
    def run(self, only: list[int] | None = None) -> None:
        fb_issues = self.fb.list_issues(self.cfg.feedback_repo, "all")
        try:
            dev_issues = self.dev.list_issues(self.cfg.dev_repo, "all")
        except GitHubError as e:
            if not self.cfg.dry_run:
                raise
            self.warnings.append(f"Could not read {self.cfg.dev_repo} ({e.status}); dev issues ignored for duplicate checks.")
            dev_issues = []

        self.fb_issues = {i["number"]: i for i in fb_issues}
        self.dev_issues = {i["number"]: i for i in dev_issues}
        self.fb_to_dev = {}
        for d in dev_issues:
            meta = st.parse(d.get("body"))
            if meta and isinstance(meta.get("feedback"), int):
                self.fb_to_dev[meta["feedback"]] = d["number"]
        self.status: dict[int, str] = {}  # feedback number -> latest bot status (updated as we go)
        self.dup_of: dict[int, int] = {}  # feedback number -> feedback number it duplicates

        todo = [i for i in fb_issues if i["state"] == "open" and (not only or i["number"] in only)]
        self.comments = {
            i["number"]: self.fb.list_comments(self.cfg.feedback_repo, i["number"]) if i.get("comments", 1) else []
            for i in todo
        }
        for issue in todo:
            bot_comments = self._state_comments(self.comments[issue["number"]])
            if bot_comments:
                s = st.parse(bot_comments[-1]["body"])
                self.status[issue["number"]] = s.get("status", "")
                if isinstance(s.get("duplicate_of"), int):
                    self.dup_of[issue["number"]] = s["duplicate_of"]

        triaged = 0
        for issue in todo:
            try:
                did_triage = self.process(issue, allow_triage=triaged < self.cfg.max_issues_per_run)
                triaged += did_triage
            except Exception as e:  # keep going; one bad issue should not block the queue
                log.exception("feedback#%s failed", issue["number"])
                self.entries.append(Entry(issue["number"], issue["title"], "error", repr(e)[:300]))

    def process(self, issue: dict, allow_triage: bool) -> bool:
        n = issue["number"]
        labels = {lbl["name"] for lbl in issue.get("labels", [])}
        if labels & SKIP_LABELS:
            return False
        comments = self.comments[n]
        bot_comments = self._state_comments(comments)
        state_ids = {c["id"] for c in bot_comments}
        human = [c for c in comments if c["id"] not in state_ids and not c["user"]["login"].endswith("[bot]")]
        last = bot_comments[-1] if bot_comments else None
        state = st.parse(last["body"]) if last else None

        if state is None:
            if not allow_triage:
                return False
            self.triage(issue, human, state=None)
            return True
        status = state.get("status")
        new_human = [c for c in human if c["id"] > state.get("last_comment_id", 0)]
        body_changed = state.get("body_hash") != st.body_hash(issue)
        if status == "needs_info" and (new_human or body_changed) and allow_triage:
            self.triage(issue, human, state=state)
            return True
        if status in ("accepted", "resolved"):
            self.follow_up(issue, last, state, new_human, body_changed)
        return False

    # ---------- triage ----------
    def candidates(self, issue: dict, human: list[dict]) -> list[dict]:
        n = issue["number"]
        pool: dict[str, dict] = {}
        for m, other in self.fb_issues.items():
            # Only older reports or already-forwarded ones can be duplicate targets, so duplicates never form cycles.
            if m == n or (m > n and m not in self.fb_to_dev):
                continue
            status = self.status.get(m) or ("closed" if other["state"] == "closed" else "untriaged")
            if m in self.fb_to_dev:
                status += f", forwarded as dev#{self.fb_to_dev[m]}"
            pool[f"feedback#{m}"] = {"key": f"feedback#{m}", "status": f"feedback, {status}", "title": other["title"], "body": other.get("body")}
        mirrored = set(self.fb_to_dev.values())
        for m, d in self.dev_issues.items():
            if m not in mirrored:
                pool[f"dev#{m}"] = {"key": f"dev#{m}", "status": f"developer tracker, {d['state']}", "title": d["title"], "body": d.get("body")}
        query = "\n".join([issue["title"], issue.get("body") or ""] + [c.get("body") or "" for c in human])
        ranked = rank(query, {k: f"{v['title']}\n{v['body'] or ''}" for k, v in pool.items()}, MAX_CANDIDATES)
        return [pool[k] for k, score in ranked if score >= MIN_SIMILARITY]

    def triage(self, issue: dict, human: list[dict], state: dict | None) -> None:
        n = issue["number"]
        entry = Entry(n, issue["title"], "")
        self.entries.append(entry)
        cands = self.candidates(issue, human)
        if self.llm is None:
            entry.outcome, entry.detail = "skipped", "no LLM configured"
            return
        raw = self.llm.structured(SYSTEM, build_prompt(issue, human, cands), SCHEMA)
        d = Decision.from_llm(raw, {c["key"] for c in cands})
        entry.outcome = f"{d.verdict} ({d.confidence:.2f}, {d.category}/{d.priority})"
        entry.detail = d.reasoning + (f" → {d.duplicate_of}" if d.duplicate_of else "")
        new_state = {
            "v": 1,
            "body_hash": st.body_hash(issue),
            "last_comment_id": max([c["id"] for c in human], default=0),
            "category": d.category,
            "priority": d.priority,
        }
        prior_needs_info = bool(state and state.get("status") == "needs_info")
        removed = ["needs_info"] if prior_needs_info else []

        if d.confidence < self.cfg.min_confidence:
            entry.outcome = "needs_human: " + entry.outcome
            self._fb_label(entry, n, "needs_human")
            return

        cat_label = [FEEDBACK_CATEGORY_LABELS[d.category]] if d.category in FEEDBACK_CATEGORY_LABELS else []
        if d.verdict == "accept":
            dev_no = self.forward(entry, issue, d)
            self.status[n] = "accepted"
            reply = d.reply_to_reporter or "Thanks for the report."
            self._fb_comment(
                entry, n,
                f"{reply}\n\n**Status:** forwarded to the Prove2Me developers "
                f"(triaged as {d.category}, {d.priority} priority). We'll post here when there's progress.",
                {**new_state, "status": "accepted"},
            )
            self._fb_label(entry, n, "accepted", cat_label, removed)
        elif d.verdict == "needs_info":
            self.status[n] = "needs_info"
            asks = "\n".join(f"- {m}" for m in d.missing_info)
            reply = d.reply_to_reporter or "Thanks for the report."
            self._fb_comment(
                entry, n,
                f"{reply}\n\nBefore we can forward this to the developers, could you add:\n{asks}\n\n"
                "Reply in this thread or edit the issue; it will be re-reviewed automatically.",
                {**new_state, "status": "needs_info"},
            )
            if not prior_needs_info:
                self._fb_label(entry, n, "needs_info", cat_label)
        elif d.verdict == "duplicate":
            self.status[n] = "duplicate"
            target = d.duplicate_of
            kind, num = target.split("#")
            dev_no = int(num) if kind == "dev" else self._root_dev(int(num))
            if kind == "feedback":
                self.dup_of[n] = int(num)
            if dev_no is not None:
                extra = f"\n\nNew details:\n{d.new_info_for_devs}" if d.new_info_for_devs else ""
                self._dev_comment(
                    entry, dev_no,
                    f"Another report appears to duplicate this: {issue['html_url']} (by @{issue['user']['login']}).{extra}",
                )
            where = f"#{num}" if kind == "feedback" else "an issue the developers are already tracking"
            reply = d.reply_to_reporter or "Thanks for the report."
            self._fb_comment(
                entry, n,
                f"{reply}\n\nThis looks like a duplicate of {where}"
                + (", so we've added your details there for the developers." if dev_no is not None else ".")
                + " If you think it's a different problem, reply here and explain the difference.",
                {**new_state, "status": "duplicate", "duplicate_of": int(num) if kind == "feedback" else None},
            )
            self._fb_label(entry, n, "duplicate", [], removed)
            if self.cfg.close_duplicates:
                self._fb_close(entry, n, "not_planned")
        else:
            self.status[n] = "invalid"
            self._fb_comment(
                entry, n,
                (d.reply_to_reporter or "Thanks for reaching out.")
                + "\n\nThis doesn't look like something we can act on as a Prove2Me issue. "
                "If we misunderstood, reply here with more context.",
                {**new_state, "status": "invalid"},
            )
            self._fb_label(entry, n, "invalid", [], removed)
            if self.cfg.close_invalid:
                self._fb_close(entry, n, "not_planned")

    def _root_dev(self, m: int):
        seen = set()
        while m not in self.fb_to_dev and m in self.dup_of and m not in seen:
            seen.add(m)
            m = self.dup_of[m]
        return self.fb_to_dev.get(m)

    def forward(self, entry: Entry, issue: dict, d: Decision):
        n = issue["number"]
        if n in self.fb_to_dev:  # already forwarded (e.g. state comment lost)
            return self.fb_to_dev[n]
        body = (
            f"{d.dev_summary}\n\n---\n"
            f"**Source:** {issue['html_url']} (reported by @{issue['user']['login']})  \n"
            f"**Triage:** {d.category}, {d.priority} priority, confidence {d.confidence:.2f}\n\n"
            f"{st.render({'feedback': n})}"
        )
        labels = [DEV_SOURCE_LABEL[0]]
        dev_no = self._dev_create(entry, d.dev_title or issue["title"], body, labels)
        self.fb_to_dev[n] = dev_no
        return dev_no

    # ---------- follow-up on forwarded issues ----------
    def follow_up(self, issue: dict, last: dict, state: dict, new_human: list[dict], body_changed: bool) -> None:
        n = issue["number"]
        dev_no = self.fb_to_dev.get(n)
        if not isinstance(dev_no, int):
            return
        entry = Entry(n, issue["title"], "follow-up")
        if new_human or body_changed:
            for c in new_human:
                quoted = "\n".join("> " + line for line in (c.get("body") or "").splitlines())
                self._dev_comment(entry, dev_no, f"New comment from @{c['user']['login']} on {c['html_url']}:\n\n{quoted}")
            if body_changed:
                self._dev_comment(entry, dev_no, f"The reporter edited the original report: {issue['html_url']}")
            state = {**state, "last_comment_id": max([state.get("last_comment_id", 0)] + [c["id"] for c in new_human]),
                     "body_hash": st.body_hash(issue)}
            self._save_state_silently(entry, last, state)

        dev = self.dev_issues.get(dev_no)
        if state.get("status") == "accepted" and dev and dev["state"] == "closed":
            if dev.get("state_reason") == "not_planned":
                msg = "The developers have decided not to pursue this for now. Thanks again for the report."
            else:
                msg = "The developers have marked this as resolved. If you still see the problem, reply here with details."
            self._fb_comment(entry, n, msg, {**state, "status": "resolved"})
            self._fb_label(entry, n, "resolved", [], ["accepted"])
            if self.cfg.close_when_resolved:
                self._fb_close(entry, n, "completed" if dev.get("state_reason") != "not_planned" else "not_planned")
        if entry.actions:
            self.entries.append(entry)

    # ---------- report ----------
    def report(self) -> str:
        mode = "DRY RUN (nothing posted)" if self.cfg.dry_run else "LIVE"
        lines = [f"# Prove2Me triage report — {mode}", ""]
        lines += [f"> ⚠️ {w}" for w in self.warnings]
        if not self.entries:
            return "\n".join(lines + ["Nothing to do."])
        lines += ["| Issue | Outcome | Reasoning |", "|---|---|---|"]
        for e in self.entries:
            link = f"[#{e.number}](https://github.com/{self.cfg.feedback_repo}/issues/{e.number})"
            lines.append(f"| {link} {e.title.replace('|', '/')} | {e.outcome} | {e.detail.replace('|', '/').replace(chr(10), ' ')} |")
        lines += ["", "## Actions"]
        for e in self.entries:
            for a in e.actions:
                lines.append(f"- #{e.number}: {a.replace(chr(10), ' ')}")
        return "\n".join(lines)
