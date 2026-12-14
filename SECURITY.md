# Security

Please report security problems or abuse of the live site (https://rilindja.xhepi.dev) privately through GitHub's [private vulnerability reporting](../../security/advisories/new) rather than in a public issue.

## Running your own copy

The hosted app makes paid calls (OpenRouter, AWS). Before exposing a copy publicly:

- set a credit limit on the OpenRouter key,
- give the server read-only AWS credentials (`deploy/iam-query-policy.json`),
- keep the cost guards on: `RATE_LIMIT_PER_MINUTE`, `DAILY_QUESTION_CAP`, `SCAN_RATE_PER_MINUTE`, `DAILY_SCAN_CAP`,
- put the app behind a reverse proxy that sets `X-Forwarded-For`; the rate limits trust its last entry.
