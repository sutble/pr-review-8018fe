# Challenge: Automated PR Reviewer

Build a system that automatically reviews pull requests in a codebase and posts meaningful, actionable feedback.

## What your system should do

1. Fetch the PR diff from GitHub (branch, changed files, line-level diffs)
2. Analyze changes for common issues: bugs, style, security, performance, concurrency
3. Generate specific, actionable comments tied to exact lines, not generic fluff like "consider adding error handling"
4. Post inline comments on the correct lines in the PR

## Test repository

Use this repo as the target. The `parallel-map-stage` branch has an open PR that parallelizes chunk summarization. It contains real, intentional gaps. A good agent should catch most of them; a great one should catch all.

## Part 1: Architecture

Consider the problem and design your system architecture. Please feel free to ask us questions, do research, and use AI or other tools freely. Show how you think through problems, and ultimately create the design document you'll use in Part 2.

## Part 2: Implementation

Use Claude to implement your architecture from Part 1. Test and iterate on your system on your own. Then, when you're ready, we'll provide a PR to run a final test against.
