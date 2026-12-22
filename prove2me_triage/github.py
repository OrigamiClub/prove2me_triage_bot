import logging

import requests

log = logging.getLogger(__name__)
API = "https://api.github.com"


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status


class GitHub:
    def __init__(self, token: str | None):
        self.session = requests.Session()
        self.session.headers.update(
            {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        )
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method: str, path: str, **kwargs):
        url = path if path.startswith("http") else f"{API}{path}"
        resp = self.session.request(method, url, timeout=30, **kwargs)
        if resp.status_code >= 400:
            raise GitHubError(resp.status_code, resp.text[:300])
        return resp

    def _paginate(self, path: str, params: dict | None = None) -> list[dict]:
        items: list[dict] = []
        url: str | None = path
        params = {"per_page": 100, **(params or {})}
        while url:
            resp = self._request("GET", url, params=params)
            items.extend(resp.json())
            url = resp.links.get("next", {}).get("url")
            params = None
        return items

    def whoami(self) -> str | None:
        try:
            return self._request("GET", "/user").json()["login"]
        except GitHubError:
            return None

    def list_issues(self, repo: str, state: str = "all") -> list[dict]:
        issues = self._paginate(f"/repos/{repo}/issues", {"state": state, "direction": "asc"})
        return [i for i in issues if "pull_request" not in i]

    def get_issue(self, repo: str, number: int) -> dict:
        return self._request("GET", f"/repos/{repo}/issues/{number}").json()

    def list_comments(self, repo: str, number: int) -> list[dict]:
        return self._paginate(f"/repos/{repo}/issues/{number}/comments")

    def create_comment(self, repo: str, number: int, body: str) -> dict:
        return self._request("POST", f"/repos/{repo}/issues/{number}/comments", json={"body": body}).json()

    def update_comment(self, repo: str, comment_id: int, body: str) -> dict:
        return self._request("PATCH", f"/repos/{repo}/issues/comments/{comment_id}", json={"body": body}).json()

    def add_labels(self, repo: str, number: int, labels: list[str]) -> None:
        self._request("POST", f"/repos/{repo}/issues/{number}/labels", json={"labels": labels})

    def remove_label(self, repo: str, number: int, label: str) -> None:
        try:
            self._request("DELETE", f"/repos/{repo}/issues/{number}/labels/{requests.utils.quote(label)}")
        except GitHubError as e:
            if e.status != 404:
                raise

    def ensure_label(self, repo: str, name: str, color: str, description: str = "") -> None:
        try:
            self._request("POST", f"/repos/{repo}/labels", json={"name": name, "color": color, "description": description})
        except GitHubError as e:
            if e.status != 422:  # already exists
                raise

    def create_issue(self, repo: str, title: str, body: str, labels: list[str]) -> dict:
        return self._request("POST", f"/repos/{repo}/issues", json={"title": title, "body": body, "labels": labels}).json()

    def close_issue(self, repo: str, number: int, reason: str = "completed") -> None:
        self._request("PATCH", f"/repos/{repo}/issues/{number}", json={"state": "closed", "state_reason": reason})
