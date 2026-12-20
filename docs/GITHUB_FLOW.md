# Hybrid GitHub workflow

Keep one long-lived branch, `main`. Agents work in temporary branches. The owner reviews protected changes. This procedure does not authorize releases or lift the Phase 2 hold.

## Ordinary work

1. Fetch and branch from current main. Use a scoped `codex/` branch. Review staged changes and open a PR. Keep unfinished work in draft.
2. The [read-only CI workflow](../.github/workflows/architecture.yml) checks direct includes and links both Linux x64 production variants. It runs neither binary. Device validation and benchmarks stay with the owner.
3. The [trusted review workflow](../.github/workflows/owner-review.yml) reads changed paths from GitHub, including previous filenames. It posts `architecture/owner` on the PR head. It never executes code from the PR. Missing or incomplete evidence must block merging.
4. Enable auto-merge only for reviewed, authorized work. Update a stale branch from main and wait for fresh checks. After merge, GitHub removes eligible temporary branches. Sync the other device when available.

## When the owner must act

For protected changes, open **Actions → Architecture review** for the PR and compare its head SHA with the reviewed revision. Choose **Review deployments → architecture-owner** and approve or reject. No software is deployed by this job. Approval covers only this change. A new head triggers a new review.

Protected paths include agent instructions, CODEOWNERS, GitHub workflows and settings in the repository, build entry points, the architecture checker and baseline, named contract documents, public native interfaces, vendored code and most flat native headers. The workflow contains the exact list. Record a semantic exception in a protected contract document even when the implementation path alone would pass.

## Limits and recovery

The [main ruleset](https://github.com/Topurrra/vkllm/rules/30041429) requires an up-to-date PR, resolved review threads, the three build and lint checks, and `architecture/owner`. Direct pushes, force pushes and deletion are blocked. Review rules cannot determine correctness from filenames. Enable auto-merge separately for each authorized PR.

If **Architecture review** fails before any job starts, check the [repository Actions policy](https://github.com/Topurrra/vkllm/settings/actions/rules/36683). GitHub [blocks `pull_request_target` by default on public repositories](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target). Only `.github/workflows/owner-review.yml` has explicit permission to use this event. Keep the permission scoped to that path and the workflow limited to trusted metadata. Never run PR code in it.

The owner chose to keep one GitHub account for now. Separate identities are deferred and do not block Phase 0. The sole administrator can review a run they started. GitHub cannot tell who is using those credentials. Only the human may approve. Agents must never approve or bypass a review. Revisit separate, restricted accounts before relying on GitHub to enforce that distinction.

**Observed workflow.** [PR #10](https://github.com/Topurrra/vkllm/pull/10) changed an ordinary docs link and auto-merged after all four checks passed. [PR #11](https://github.com/Topurrra/vkllm/pull/11) changed this guide. [The review](https://github.com/Topurrra/vkllm/actions/runs/50613887233) waited for the owner, accepted approval of `8828233` and reported success. The owner merged it separately as `172f1ed`. No rejection or approval-after-new-commit scenario was exercised in that pair.

If a check stalls, inspect the failed run and current SHA. Update a stale branch or reopen the PR to refresh review. Never merge around a failure. Only the human owner should repair a misconfigured rule or environment in repository settings. A new agent machine should first fast-forward main and read AGENTS.md.
