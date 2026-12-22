import itertools

import pytest

from prove2me_triage import state as st
from prove2me_triage.bot import Bot
from prove2me_triage.config import Config
from prove2me_triage.similarity import rank
from prove2me_triage.triage import Decision

_ids = itertools.count(1000)


def make_issue(n, title, body="", state="open", labels=(), user="alice"):
    return {
        "number": n, "title": title, "body": body, "state": state, "state_reason": None,
        "labels": [{"name": x} for x in labels], "user": {"login": user},
        "created_at": "2026-12-01T00:00:00Z", "html_url": f"https://github.com/fb/repo/issues/{n}",
    }


def make_comment(body, user="alice"):
    i = next(_ids)
    return {"id": i, "body": body, "user": {"login": user}, "created_at": "2026-12-02T00:00:00Z",
            "html_url": f"https://github.com/fb/repo/issues/1#issuecomment-{i}"}


class FakeGitHub:
    def __init__(self, issues=None, comments=None):
        self.issues = {i["number"]: i for i in issues or []}
        self.comments = comments or {}
        self.calls = []
        self.next_number = 100

    def whoami(self):
        return "triage-bot"

    def list_issues(self, repo, state="all"):
        return list(self.issues.values())

    def list_comments(self, repo, n):
        return self.comments.get(n, [])

    def create_comment(self, repo, n, body):
        c = make_comment(body, user="triage-bot")
        self.comments.setdefault(n, []).append(c)
        self.calls.append(("comment", n, body))
        return c

    def update_comment(self, repo, cid, body):
        for cs in self.comments.values():
            for c in cs:
                if c["id"] == cid:
                    c["body"] = body
        self.calls.append(("update_comment", cid, body))

    def add_labels(self, repo, n, labels):
        self.calls.append(("labels", n, labels))

    def remove_label(self, repo, n, label):
        self.calls.append(("unlabel", n, label))

    def ensure_label(self, repo, *a):
        pass

    def create_issue(self, repo, title, body, labels):
        self.next_number += 1
        self.issues[self.next_number] = make_issue(self.next_number, title, body)
        self.calls.append(("create_issue", self.next_number, title, body))
        return {"number": self.next_number}

    def close_issue(self, repo, n, reason="completed"):
        self.calls.append(("close", n, reason))


class FakeLLM:
    def __init__(self, decisions):
        self.decisions = decisions  # number -> dict
        self.prompts = []

    def structured(self, system, user, schema, name="x"):
        self.prompts.append(user)
        n = int(user.split("feedback#")[1].split()[0])
        base = {"verdict": "accept", "confidence": 0.9, "reasoning": "r", "category": "bug", "priority": "high",
                "duplicate_of": None, "missing_info": [], "dev_title": "Dev title", "dev_summary": "Summary",
                "new_info_for_devs": "", "reply_to_reporter": "Thanks!"}
        return {**base, **self.decisions.get(n, {})}


def cfg(**kw):
    base = dict(feedback_repo="fb/repo", dev_repo="dev/repo", feedback_token=None, dev_token=None,
                llm_provider="anthropic", llm_model="m", llm_api_key="k", dry_run=False, close_duplicates=False,
                close_invalid=False, close_when_resolved=False, min_confidence=0.6, max_issues_per_run=30)
    return Config(**{**base, **kw})


def test_state_roundtrip():
    s = {"status": "accepted", "dev_issue": 3}
    text = "hello\n" + st.render(s)
    assert st.parse(text) == s
    assert st.parse(st.replace(text, {"status": "resolved"})) == {"status": "resolved"}


def test_similarity_prefers_related():
    docs = {"a": "Disproof check leaves universe levels unresolved", "b": "API: batch status reads"}
    assert rank("universe level metavariables in disproof _check", docs, 2)[0][0] == "a"


def test_accept_forwards_and_comments():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "submission abc fails with error X")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    created = [c for c in dev.calls if c[0] == "create_issue"]
    assert len(created) == 1 and "fb/repo/issues/1" in created[0][3]
    assert st.parse(created[0][3]) == {"feedback": 1}
    comment = [c for c in fb.calls if c[0] == "comment"][0]
    assert st.parse(comment[2])["status"] == "accepted" and "101" not in comment[2]
    assert ("labels", 1, ["triage: forwarded", "bug"]) in fb.calls


def test_idempotent_second_run():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")])
    dev = FakeGitHub()
    llm = FakeLLM({})
    Bot(cfg(), fb, dev, llm).run()
    Bot(cfg(), fb, dev, llm).run()
    assert len(llm.prompts) == 1
    assert len([c for c in dev.calls if c[0] == "create_issue"]) == 1


def test_dry_run_posts_nothing():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")])
    dev = FakeGitHub()
    bot = Bot(cfg(dry_run=True), fb, dev, FakeLLM({}))
    bot.run()
    assert fb.calls == [] and dev.calls == []
    assert "create dev issue" in bot.report()


def test_duplicate_of_forwarded_issue_comments_on_dev_issue():
    fb = FakeGitHub([make_issue(1, "Universe levels unresolved in _check", "a"),
                     make_issue(2, "Universe level metavariables in _check", "b")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({2: {"verdict": "duplicate", "duplicate_of": "feedback#1", "new_info_for_devs": "extra repro"}})).run()
    dev_comments = [c for c in dev.calls if c[0] == "comment"]
    assert dev_comments and dev_comments[0][1] == 101 and "extra repro" in dev_comments[0][2]
    fb_comment = [c for c in fb.calls if c[0] == "comment" and c[1] == 2][0][2]
    assert "duplicate of #1" in fb_comment and "dev/repo" not in fb_comment


def test_hallucinated_duplicate_is_downgraded():
    d = Decision.from_llm({"verdict": "duplicate", "confidence": 0.9, "duplicate_of": "feedback#99"}, {"feedback#1"})
    assert d.verdict == "accept" and d.confidence <= 0.5


def test_low_confidence_goes_to_human():
    fb = FakeGitHub([make_issue(1, "Something", "x")])
    Bot(cfg(), fb, FakeGitHub(), FakeLLM({1: {"confidence": 0.3}})).run()
    assert fb.calls == [("labels", 1, ["triage: needs-human"])]


def test_needs_info_then_retriage_on_reply():
    fb = FakeGitHub([make_issue(1, "It broke", "help")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({1: {"verdict": "needs_info", "missing_info": ["submission ID"]}})).run()
    assert "submission ID" in [c for c in fb.calls if c[0] == "comment"][0][2]
    assert not dev.calls
    llm = FakeLLM({})
    Bot(cfg(), fb, dev, llm).run()  # no reply yet -> no re-triage
    assert not llm.prompts
    fb.comments[1].append(make_comment("submission ID is abc-123"))
    Bot(cfg(), fb, dev, llm).run()
    assert len(llm.prompts) == 1 and "abc-123" in llm.prompts[0]
    assert [c for c in dev.calls if c[0] == "create_issue"]
    assert ("unlabel", 1, "triage: needs-info") in fb.calls


def test_followup_relays_comments_and_resolution():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    fb.comments[1].append(make_comment("another repro: xyz", user="bob"))
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    relays = [c for c in dev.calls if c[0] == "comment"]
    assert len(relays) == 1 and "xyz" in relays[0][2]
    Bot(cfg(), fb, dev, FakeLLM({})).run()  # relayed once only
    assert len([c for c in dev.calls if c[0] == "comment"]) == 1
    dev.issues[101]["state"] = "closed"
    dev.issues[101]["state_reason"] = "completed"
    Bot(cfg(close_when_resolved=True), fb, dev, FakeLLM({})).run()
    assert any(c[0] == "comment" and "resolved" in c[2] for c in fb.calls)
    assert ("close", 1, "completed") in fb.calls


def test_skip_label_respected():
    fb = FakeGitHub([make_issue(1, "x", "y", labels=["triage: skip"])])
    llm = FakeLLM({})
    Bot(cfg(), fb, FakeGitHub(), llm).run()
    assert not llm.prompts


@pytest.mark.parametrize("verdict,label", [("invalid", "invalid")])
def test_invalid(verdict, label):
    fb = FakeGitHub([make_issue(1, "buy cheap stuff", "spam")])
    Bot(cfg(close_invalid=True), fb, FakeGitHub(), FakeLLM({1: {"verdict": verdict}})).run()
    assert ("labels", 1, [label]) in fb.calls and ("close", 1, "not_planned") in fb.calls


def test_forged_state_marker_from_public_user_is_ignored():
    forged = make_comment("hi " + st.render({"status": "accepted"}), user="mallory")
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")], {1: [forged]})
    llm = FakeLLM({})
    Bot(cfg(), fb, FakeGitHub(), llm).run()
    assert len(llm.prompts) == 1


def test_later_untriaged_issue_is_not_a_duplicate_candidate():
    fb = FakeGitHub([make_issue(1, "Universe levels unresolved in _check", "a"),
                     make_issue(2, "Universe levels unresolved in _check", "b")])
    llm = FakeLLM({})
    Bot(cfg(dry_run=True), fb, FakeGitHub(), llm).run()
    assert "feedback#2" not in llm.prompts[0] and "feedback#1" in llm.prompts[1]


def test_duplicate_chain_reaches_root_dev_issue():
    fb = FakeGitHub([make_issue(1, "Universe levels unresolved", "a"),
                     make_issue(2, "Universe levels unresolved again", "b"),
                     make_issue(3, "Universe levels unresolved third", "c")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({2: {"verdict": "duplicate", "duplicate_of": "feedback#1"},
                                 3: {"verdict": "duplicate", "duplicate_of": "feedback#2", "new_info_for_devs": "third"}})).run()
    assert [c[1] for c in dev.calls if c[0] == "comment"] == [101, 101]


def test_reply_after_resolution_is_relayed():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    dev.issues[101]["state"], dev.issues[101]["state_reason"] = "closed", "completed"
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    fb.comments[1].append(make_comment("still broken on abc"))
    Bot(cfg(), fb, dev, FakeLLM({})).run()
    assert any(c[0] == "comment" and "still broken" in c[2] for c in dev.calls)
    assert len([c for c in fb.calls if c[0] == "comment" and "resolved" in c[2]]) == 1


def test_unmarked_comment_from_bot_account_counts_as_human():
    fb = FakeGitHub([make_issue(1, "It broke", "help")])
    dev = FakeGitHub()
    Bot(cfg(), fb, dev, FakeLLM({1: {"verdict": "needs_info"}})).run()
    fb.comments[1].append(make_comment("maintainer note: submission abc-123", user="triage-bot"))
    llm = FakeLLM({})
    Bot(cfg(), fb, dev, llm).run()
    assert len(llm.prompts) == 1 and "abc-123" in llm.prompts[0]


def test_dry_run_reads_existing_state():
    fb = FakeGitHub([make_issue(1, "Verifier crash", "details")])
    Bot(cfg(), fb, FakeGitHub(), FakeLLM({})).run()
    llm = FakeLLM({})
    Bot(cfg(dry_run=True), fb, FakeGitHub(), llm).run()
    assert not llm.prompts
