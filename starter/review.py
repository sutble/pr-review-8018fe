"""Review a pull request.

    python starter/review.py owner/repo 1          # print comments
    python starter/review.py owner/repo 1 --post   # post them to the PR
"""

import argparse
import subprocess

from github import fetch_pr, post_comment


def ask_claude(prompt: str) -> str:
    """Send a prompt to the local `claude` CLI and return its text reply."""
    result = subprocess.run(["claude", "-p"], input=prompt, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"claude failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def review(repo: str, pr: dict) -> list[dict]:
    """Return comments as [{"path": str, "line": int, "body": str}, ...]."""
    raise NotImplementedError("Your system goes here")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", help="owner/repo")
    parser.add_argument("number", type=int)
    parser.add_argument("--post", action="store_true")
    args = parser.parse_args()

    pr = fetch_pr(args.repo, args.number)
    for c in review(args.repo, pr):
        print(f"{c['path']}:{c['line']}\n{c['body']}\n")
        if args.post:
            url = post_comment(
                args.repo, args.number, pr["head_sha"], c["path"], c["line"], c["body"]
            )
            print(f"posted: {url}\n")


if __name__ == "__main__":
    main()
