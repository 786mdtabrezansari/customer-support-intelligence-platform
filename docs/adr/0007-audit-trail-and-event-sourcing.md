# ADR 0007: Audit Trail & SLA Event Tracking via Immutable Event Log Pattern

## Status

Status: **Accepted**

## Context

In enterprise customer support systems, tickets undergo complex lifecycles involving state changes (`OPEN` $\rightarrow$ `ASSIGNED` $\rightarrow$ `IN_PROGRESS` $\rightarrow$ `ESCALATED` $\rightarrow$ `RESOLVED`), agent reassignments, priority overrides, and SLA status transitions (`ON_TRACK` $\rightarrow$ `APPROACHING_DEADLINE` $\rightarrow$ `BREACHED`).

The platform requires:

1. **Verifiable Auditability:** Answering who changed a ticket's status, who it was reassigned to, and exactly when each event occurred.
2. **SLA Compliance Verification:** Disputing or validating whether an SLA was breached requires an exact timestamped chronological record of agent actions and system notifications.
3. **High-Performance Querying:** Routine queue lookups must filter tickets by current status and priority instantly without replaying an entire event stream from scratch.

We evaluated three data patterns:

- **Pattern A (Mutable Columns Only):** Overwrite columns (`status`, `assigned_agent_id`, `sla_status`) directly in the `tickets` table without preserving history.
- **Pattern B (Pure Event Sourcing):** Store only events (`TicketCreated`, `TicketAssigned`, `SLAWarned`); reconstruct ticket state dynamically by replaying events on every read request.
- **Pattern C (State Table + Immutable Event Log):** Maintain current state in a materialized `tickets` row while atomically writing an immutable event record to `ticket_events` upon every mutation within the same database transaction.

## Decision

We adopt **Pattern C: State Table + Immutable Event Log**.

```sql
-- Atomic Transaction on every state transition:
BEGIN;
  -- 1. Mutate current state for rapid O(1) query indexing
  UPDATE tickets 
  SET status = 'IN_PROGRESS', first_responded_at = NOW(), updated_at = NOW() 
  WHERE id = '9c39fa42-...';

  -- 2. Append immutable historical event
  INSERT INTO ticket_events (id, ticket_id, event_type, old_value, new_value, triggered_by_user_id, notes, created_at)
  VALUES (gen_random_uuid(), '9c39fa42-...', 'STATUS_CHANGE', 'ASSIGNED', 'IN_PROGRESS', '3b18c...', 'Agent sent initial reply', NOW());
COMMIT;
```

### Rationale

1. **Query Velocity vs. Audit Fidelity:** Pure event sourcing adds significant query latency and projection complexity when querying dashboards with thousands of tickets. Storing the latest state directly on `tickets` allows Postgres B-Tree indexes to satisfy queue filters in single-digit milliseconds.
2. **Zero Historical Data Loss:** By appending an immutable `ticket_events` record within the same ACID transaction, historical transitions cannot be silently lost, deleted, or overwritten.
3. **Audit Readiness & SLA Dispute Defense:** In the event of an SLA breach claim, operations can inspect the precise chronology of timestamps and actor IDs (`triggered_by_user_id`), clearly demonstrating whether the customer or internal team was responsible for resolution delays.
4. **Analytics & Process Mining Enabler:** The event log enables downstream analytics calculating granular metrics such as "Average time spent in ASSIGNED before First Response" or "Bottlenecks during ESCALATED status."

## Consequences

### Positive

- Sub-millisecond queue lookups on the `tickets` table.
- 100% auditable history of all lifecycle transitions.
- ACID guaranteed consistency between latest state and event history.

### Negative

- Slightly increased database write overhead (two table inserts/updates per user action).
- Storage volume in `ticket_events` grows monotonically, requiring periodic table partitioning or archiving strategies at high ticket volumes.

## Implementation Alignment

- **State Table + Immutable Audit Log (Not Full Event Sourcing):** Implemented exactly under Pattern C via `Ticket` (`tickets`) + `TicketEvent` (`ticket_events`) in `src/database/models.py` and `src/services/ticket_service.py` (state is materialized on `tickets` and queried directly; `ticket_events` is append-only inside the same DB transaction and is not replayed to reconstruct state).
- **Primary Keys & Actor Representation:** Both `tickets.id` and `ticket_events.id` use **integer autoincrement primary keys (`Integer`)**, not UUIDs (`gen_random_uuid()` in the illustrative SQL snippet above is not used). Because no `users` table exists under interim `X-API-Key` auth, `ticket_events.triggered_by` is a nullable `String(100)` storing `"CUSTOMER"`, `"AGENT"`, or `"SUPERVISOR"` rather than a `triggered_by_user_id` foreign key.
- **Foreign-Key Immutability:** `TicketEvent.ticket_id` uses `ForeignKey("tickets.id", ondelete="RESTRICT")` with `passive_deletes=True` and no ORM delete cascades so audit records cannot be silently cascade-deleted.
- **Implemented `TicketEventType` Values (`src/database/models.py`):** `TICKET_CREATED`, `TICKET_ASSIGNED`, `STATUS_CHANGE`, `PRIORITY_OVERRIDE`, `AGENT_REPLY`, `ESCALATED`, `RESOLVED`, and `CLOSED`. (Every status transition emits a specific domain event such as `TICKET_CREATED`, `AGENT_REPLY`, `ESCALATED`, `RESOLVED`, or `CLOSED`.)
- **Ticket Closure Behavior (`close_ticket()`):** Transitioning `RESOLVED -> CLOSED` updates `tickets.status = 'CLOSED'` and `tickets.updated_at`, and appends a `CLOSED` audit event (`old_value='RESOLVED'`, `new_value='CLOSED'`, `triggered_by`, `notes`). **`tickets` does not persist a `closed_at` column** (`TicketDetailResponse.closed_at` remains `null`); closure timestamps are recorded via `tickets.updated_at` and the `CLOSED` event's `created_at`. Subsequent lifecycle mutations on `CLOSED` tickets raise `InvalidStateTransitionError` (`409 Conflict`).
