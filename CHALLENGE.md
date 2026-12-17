# Challenge: Automated PR Reviewer

Build a system that automatically reviews pull requests in a codebase and posts meaningful, actionable feedback.

You have 35 minutes for design and build together. Manage the time however you like. Use Claude and any other tools freely, ask us questions, and think out loud: we're interested in how you work. Afterwards we'll talk through what you built with laptops closed.

## What your system should do

1. Fetch the PR diff from GitHub (the starter kit does this)
2. Analyze changes for common issues: bugs, style, security, performance, concurrency
3. Generate specific, actionable comments tied to exact lines, not generic fluff like "consider adding error handling"
4. Post inline comments on the correct lines in the PR (the starter kit can post a comment; choosing what to post and where is up to you)

## Goal

One command that reviews the PR and posts at least one useful comment. You don't need a webhook, a server or a UI.

## Test repository

Use this repo as the target. The `parallel-map-stage` branch has an open PR that parallelizes chunk summarization. It contains real, intentional gaps.

## Starter kit

- `starter/github.py`: fetch a PR, fetch a full file, post an inline comment
- `starter/review.py`: the command to run, with an empty `review()` for you to fill in

It needs Python 3.11+, a logged-in `gh`, and the `claude` CLI. Change or replace any of it.
