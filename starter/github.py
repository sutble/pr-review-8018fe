"""GitHub plumbing for the challenge. Uses your `gh` login; standard library only."""

import json
import subprocess


def _gh(*args: str, payload: dict | None = None) -> str:
    cmd = ["gh", "api", *args]
    if payload is not None:
        cmd += ["--input", "-"]
    result = subprocess.run(
        cmd,
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"gh api failed: {result.stderr.strip()}\n{result.stdout.strip()}")
    return result.stdout


def fetch_pr(repo: str, number: int) -> dict:
    """Return title, body, head_sha, and files (each with path, status, patch)."""
    pr = json.loads(_gh(f"repos/{repo}/pulls/{number}"))
    files = json.loads(_gh(f"repos/{repo}/pulls/{number}/files?per_page=100"))
    return {
        "title": pr["title"],
        "body": pr["body"] or "",
        "head_sha": pr["head"]["sha"],
        "files": [
            {"path": f["filename"], "status": f["status"], "patch": f.get("patch", "")}
            for f in files
        ],
    }


def fetch_file(repo: str, path: str, ref: str) -> str:
    """Return a file's full contents at a commit or branch."""
    return _gh(
        f"repos/{repo}/contents/{path}?ref={ref}",
        "-H",
        "Accept: application/vnd.github.raw+json",
    )


def post_comment(repo: str, number: int, head_sha: str, path: str, line: int, body: str) -> str:
    """Post one inline comment and return its URL.

    `line` is the line number in the new version of the file. GitHub rejects
    lines that are not part of the diff.
    """
    comment = _gh(
        f"repos/{repo}/pulls/{number}/comments",
        payload={
            "commit_id": head_sha,
            "path": path,
            "line": line,
            "side": "RIGHT",
            "body": body,
        },
    )
    return json.loads(comment)["html_url"]
