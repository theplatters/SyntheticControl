# GitHub Issues

Use `gh` from this clone to manage issues and specs. Before filing the first
issue in a session, run `gh repo view --json nameWithOwner`. If the result
differs from `theplatters/SyntheticControl`, confirm the target with the user.

## Working with issues

- Publish with `gh issue create --title "..." --body-file -` and pass the body on stdin.
- Fetch with `gh issue view <n> --json number,title,body,labels,comments`.
- List with `gh issue list --state open` and filter with `--label` as needed.
- Link children with `gh issue create --parent <parent>` or `gh issue edit <parent> --add-sub-issue <child>`.
- Record dependencies with `gh issue edit <child> --add-blocked-by <blocker>`. Work can start when all blockers are closed.
- Apply or remove labels with `gh issue edit <n> --add-label "…"` or `--remove-label "…"`.
- Explain the resolution with `gh issue comment <n> --body "..."` before running `gh issue close <n>`.

## Pull requests

**PRs as a request surface: no.**

Exclude external pull requests from issue triage. If a number is ambiguous,
try `gh pr view <n>` before `gh issue view <n>`.

## Wayfinding

Use one `wayfinder:map` issue with Notes, Decisions so far and Fog sections.
Link child issues in map order and label each `wayfinder:research`,
`wayfinder:prototype`, `wayfinder:grilling` or `wayfinder:task`.

If native links are unavailable, list children in the map's task list and
start each child with `Part of #<map>`. List dependencies as `Blocked by: #<n>`.

Choose the first open, unassigned child with no open blockers. Claim it with
`gh issue edit <n> --add-assignee @me` before other writes. Comment and close
when resolved, then add a summary and link under Decisions so far.
