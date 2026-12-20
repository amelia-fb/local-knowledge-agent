# Team meeting, 10 June 2026

Company: Fernleaf Analytics (made-up). Team: data platform.

## Decisions
- We move the nightly reports from cron to Airflow by end of July.
- Jonas owns the migration; Mei reviews the DAGs.
- The old Postgres reporting replica will be shut down on 1 September.

## Action items
- Me: write the runbook for failed DAG retries.
- Mei: check that the billing export still matches after the move.

## Open question
- Do we keep the weekly CSV email to finance? Ask Carla.
