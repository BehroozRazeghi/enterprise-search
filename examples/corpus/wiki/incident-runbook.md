# Incident response runbook

Owner: Platform SRE. Applies to all production services of the Larkspur routing platform.

## Severity levels

SEV1: customer-facing outage or data loss. Page the on-call engineer and the incident commander immediately.
SEV2: degraded service for more than 10% of requests. Page the on-call engineer.
SEV3: minor impact with a workaround. Create a ticket in the OPS project.

## First 15 minutes

1. Acknowledge the page within 5 minutes.
2. Open an incident channel named inc-YYYYMMDD-short-name.
3. Post the current status on the status page for SEV1 and SEV2.

## Rollback

Roll back with `larkctl deploy rollback --service <name>`. A rollback needs no approval during an active SEV1.
For SEV2 and below, the service owner approves the rollback.

## After the incident

Write a blameless post-incident review within 5 working days. Action items are tracked in the OPS project.
