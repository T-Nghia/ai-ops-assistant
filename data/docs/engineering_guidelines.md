# Engineering Guidelines

## Code Review Policy
Every pull request requires at least one approval before merging into the
main branch. PRs that touch authentication, billing, or the payments module
require two approvals, including one from a senior engineer. Reviewers are
expected to respond within one business day.

## Branching Strategy
The team uses trunk-based development. Feature branches must be short-lived
(merged within 3 days) and are always branched from `main`. Direct pushes to
`main` are disabled; all changes go through a pull request, and CI must pass
(unit tests, linting, and type checks) before merge is allowed.

## Testing Requirements
New features must include unit tests with a minimum of 80% coverage on
changed lines. Any bug fix must include a regression test that reproduces
the original bug. Integration tests run nightly against the staging
environment, and failures block the next day's deploy.

## On-call Rotation
Engineers are on a weekly on-call rotation, Monday to Monday. The on-call
engineer is responsible for triaging production alerts within 15 minutes
during business hours and 30 minutes outside business hours. Escalation
beyond 30 minutes automatically pages the engineering manager.

## Deployment Process
Deployments to production happen automatically after merge to `main`,
gated by the CI pipeline and a canary rollout to 5% of traffic for 15
minutes before full rollout. Rollbacks can be triggered manually via the
`/deploy rollback` Slack command in #deployments.
