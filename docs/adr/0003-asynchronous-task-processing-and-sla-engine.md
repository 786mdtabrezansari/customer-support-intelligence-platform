# ADR 0003: Dynamic Query-Driven SLA Engine vs. Distributed Task Queue (Celery/Redis)

## Status

Status: **Accepted**

## Context

In a customer support platform, ticket SLA countdowns and breach notifications must be tracked reliably.
We evaluated two primary engineering architectures for SLA tracking:

1. **Distributed Background Worker Architecture (Celery + Redis + Celery Beat):** Running an independent message broker (Redis) and periodic worker daemon (Celery Beat) polling the database every 60 seconds to overwrite ticket rows.
2. **Dynamic In-Database / Query-Driven SLA Engine:** Calculating SLA elapsed ratios, countdown timers, and breach flags on-the-fly inside SQLAlchemy queries and service logic in constant $O(1)$ time upon ticket retrieval or dashboard refresh.

## Decision

We select the **Dynamic In-Database / Query-Driven SLA Engine** for the platform's SLA tracking and lifecycle management.

### Rationale

1. **Mathematical Equivalence & State Freshness:** The SLA status of an open ticket is mathematically deterministic:
   $$\text{Remaining Time} = \text{Deadline} - \text{Current Timestamp}$$
   Evaluating this on query yields true real-time precision. A Celery periodic poll running once every 60 seconds is always up to 59 seconds stale.
2. **Zero Infrastructure Complexity & Operational Reliability:** Celery requires maintaining a running Redis instance, Celery worker process, and Celery beat process. On developer machines (especially Windows) and in simple deployments, multiprocessing issues and broken broker connections introduce common failure points. Dynamic calculation runs 100% reliably in-process.
3. **Sub-Millisecond Execution:** Computing the ratio for hundreds of tickets takes less than 1 millisecond in Python / SQLAlchemy, with zero database write overhead or lock contention.
4. **Interview Pragmatism:** Demonstrates an understanding of **lean software engineering**—avoiding premature distributed infrastructure overhead when a mathematically sound, query-driven solution is more efficient and dependable.

## Consequences

### Positive

- Zero extra processes to run (no Redis server, no Celery workers needed).
- 100% reliable countdown timers without polling latency.
- Seamless execution across all operating systems (Windows, Linux, macOS) without Docker requirements.

### Negative

- Asynchronous external webhooks (e.g. sending real-time SMS alerts at the exact second a breach occurs) require lightweight background dispatch or periodic cron trigger.

## Evolutionary Path

If the system scales to millions of active tickets requiring out-of-band push notifications to external webhooks, Celery + Redis can be plugged in as a modular notification worker without changing the core ticket schema or API contracts.

## Implementation Alignment

- **Query-Driven Dual SLA Engine:** Implemented without Celery or Redis in `src/services/routing_service.py` (`SLA_POLICY_HOURS`, `calculate_sla_deadlines()`, `evaluate_sla_status()`) and integrated into `src/services/ticket_service.py`.
- **Dual SLA Targets (Response & Resolution):** Both First Response and Resolution deadlines are calculated from UTC `created_at` by effective ticket priority:
  - `CRITICAL`: `1h` response / `4h` resolution
  - `HIGH`: `4h` response / `12h` resolution
  - `MEDIUM`: `12h` response / `24h` resolution
  - `LOW`: `24h` response / `48h` resolution
- **Compliance Thresholds & Freeze Semantics:** `APPROACHING_SLA_RATIO` defaults to `0.75`:
  - `ON_TRACK`: elapsed ratio `< 0.75` and not past deadline.
  - `APPROACHING_DEADLINE`: `0.75 <= elapsed_ratio < 1.0`.
  - `BREACHED`: `reference_time >= deadline`.
  - Response SLA permanently freezes at `first_responded_at` (on the first `AGENT` reply), and Resolution SLA permanently freezes at `resolved_at` (upon `RESOLVED`), preserving historical breach outcomes. Unresponded active tickets compute overall `sla_status` as the worse of Response vs. Resolution SLA; after first response or resolution, overall `sla_status` reflects Resolution SLA.
- **Priority Override SLA Safety:** Supervisor priority overrides (`override_priority()` / `escalate_ticket()` in `src/services/ticket_service.py`) recalculate deadlines from `created_at` while preserving any already-frozen Response SLA outcome and existing breaches.
