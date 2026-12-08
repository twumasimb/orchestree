# Security policy

## Supported versions

Orchestree is in early development. Only the latest release gets security fixes.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: on the repository's **Security** tab, choose **Report a vulnerability**, or go to <https://github.com/twumasimb/orchestree/security/advisories/new>.

Include what an attacker can do, the smallest code that shows it, and the version you tested. I aim to reply within a week. Please don't disclose the issue publicly until a fix is released.

## What counts

Orchestree sends tool descriptions, the task, and previews of input values to the model you configure. Things we treat as vulnerabilities include:

- a planner-generated tree that calls a tool or passes a value the plan validator should have rejected,
- input values that look like credentials reaching the model despite the preview filter,
- a crafted task or tool output that makes Orchestree run code outside the tools you registered.

What a model says or decides on its own (a wrong plan, a wrong answer) is a bug, not a vulnerability; report it as an issue.
