"""Agent Workbench UI components — Queue & Ticket Detail Inspector (Phase 7 Step 7.4.2).

Strict ADR 0006 compliance: communicates with FastAPI exclusively through
``SupportAPIClient`` and delegates all contract validation, live-SLA sorting,
capability rules, and formatting to ``src.ui.components.workbench_logic``.
Never imports ``src.database``, ``src.services``, ``src.ml``, ``src.core.config``,
or ``src.schemas``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

import streamlit as st

from src.ui.api_client import (
    APIClientError,
    APIConflictError,
    APIConnectionError,
    APIForbiddenError,
    APINotFoundError,
    APIUnauthorizedError,
    APIValidationError,
    SupportAPIClient,
)
from src.ui.components.sidebar import get_api_client
from src.ui.components.sla_badges import (
    format_human_review_badge,
    format_priority_badge_text,
    format_sla_badge_text,
    render_sla_badge_html,
)
from src.ui.components.workbench_logic import (
    MAX_PAGE_LIMIT,
    UI_DEFAULT_PAGE_LIMIT,
    WORKBENCH_DEPARTMENT_OPTIONS,
    WORKBENCH_PRIORITY_OPTIONS,
    WORKBENCH_SLA_STATUS_OPTIONS,
    WORKBENCH_STATUS_OPTIONS,
    build_escalate_priority_options,
    build_ticket_filter_params,
    filter_and_sort_queue_items,
    format_lifecycle_action_receipt,
    format_llm_summary_result,
    format_ticket_detail_summary,
    get_lifecycle_action_metadata,
    get_ticket_action_capabilities,
    is_draft_dirty,
    resolve_generated_draft_application,
    validate_assign_inputs,
    validate_close_inputs,
    validate_escalate_inputs,
    validate_priority_override_inputs,
    validate_reply_inputs,
    validate_resolve_inputs,
)
from src.ui.state import (
    DEFAULT_WORKBENCH_FILTERS,
    clear_ticket_draft,
    get_ticket_draft,
    init_session_state,
    is_authenticated,
    is_supervisor_view,
    set_ticket_draft,
)

_SELECTED_DETAIL_KEY: str = "ui_selected_ticket_detail"
_FILTER_VERSION_KEY: str = "_workbench_filter_version"
_LLM_RESULTS_KEY: str = "_workbench_llm_results"
_LAST_AI_REPLIES_KEY: str = "_workbench_last_ai_replies"
_PENDING_REPLACE_KEY: str = "_workbench_pending_ai_replace"
_LLM_INFLIGHT_KEY: str = "_workbench_llm_inflight"
_REPLY_INFLIGHT_KEY: str = "_workbench_reply_inflight"
_REPLY_VERSION_KEY: str = "_workbench_reply_version"
_REPLY_CONSUMED_VERSION_KEY: str = "_workbench_reply_consumed_version"
_LAST_REPLY_RECEIPT_KEY: str = "_workbench_last_reply_receipt"
_LIFECYCLE_INFLIGHT_KEY: str = "_workbench_lifecycle_inflight"
_LIFECYCLE_VERSION_KEY: str = "_workbench_lifecycle_version"
_LIFECYCLE_CONSUMED_VERSION_KEY: str = "_workbench_lifecycle_consumed_version"
_LAST_LIFECYCLE_RECEIPT_KEY: str = "_workbench_lifecycle_receipt"
_PAGE_LIMIT_OPTIONS: tuple[int, ...] = (25, 50, 100, 200)


def _format_workbench_error(exc: APIClientError, *, action: str = "load workbench data") -> str:
    """Format REST errors cleanly without exposing credentials."""
    if isinstance(exc, APIUnauthorizedError):
        return "Authentication required (401): Please sign in again with a valid Staff API key."
    if isinstance(exc, APIForbiddenError):
        return f"Access denied (403): Insufficient role permissions to {action}."
    if isinstance(exc, APINotFoundError):
        return f"Ticket not found (404): {exc.message}"
    if isinstance(exc, APIConflictError):
        return f"Action not permitted in current ticket state (409): {exc.message}"
    if isinstance(exc, APIValidationError):
        return f"Invalid request parameters (422): {exc.message}"
    if isinstance(exc, APIConnectionError):
        return f"Backend connection error while trying to {action}: {exc.message}"
    return f"Unable to {action}: {exc.message}"


def _clear_selected_ticket_state() -> None:
    st.session_state["ui_selected_ticket"] = None
    st.session_state[_SELECTED_DETAIL_KEY] = None


def render_workbench_queue(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render authenticated Agent Workbench filter bar, SLA-sorted queue, and pagination."""
    init_session_state()
    st.session_state.setdefault(_SELECTED_DETAIL_KEY, None)
    st.session_state.setdefault(_FILTER_VERSION_KEY, 0)

    if not is_authenticated():
        st.warning("Staff authentication is required to access the Agent Workbench.")
        return None

    api_key = st.session_state.get("ui_api_key") or None
    filters = st.session_state["ui_workbench_filters"]
    filter_version = int(st.session_state[_FILTER_VERSION_KEY])
    fkey = f"wb_filter_v{filter_version}"

    header_col, refresh_col, reset_col = st.columns([4, 1, 1])
    with header_col:
        st.subheader("Ticket Queue")
    with refresh_col:
        if st.button("Refresh Queue", key=f"{fkey}_refresh", use_container_width=True):
            st.rerun()
    with reset_col:
        if st.button("Reset Filters", key=f"{fkey}_reset", use_container_width=True):
            st.session_state["ui_workbench_filters"] = dict(DEFAULT_WORKBENCH_FILTERS)
            st.session_state[_FILTER_VERSION_KEY] = filter_version + 1
            for suffix in (
                "_status",
                "_priority",
                "_department",
                "_sla",
                "_review",
                "_customer_id",
                "_assigned_to",
                "_search",
                "_limit",
            ):
                st.session_state.pop(f"{fkey}{suffix}", None)
            st.rerun()

    status_options = ["ALL", *WORKBENCH_STATUS_OPTIONS]
    prio_options = ["ALL", *WORKBENCH_PRIORITY_OPTIONS]
    dept_options = ["ALL", *WORKBENCH_DEPARTMENT_OPTIONS]
    sla_options = ["ALL", *WORKBENCH_SLA_STATUS_OPTIONS]
    review_options = ["ALL", "Human Review Only", "Auto-Triaged Only"]

    cur_status = filters.get("status") or "ALL"
    cur_prio = filters.get("priority") or "ALL"
    cur_dept = filters.get("department") or "ALL"
    cur_sla = filters.get("sla_status") or "ALL"
    cur_rev_raw = filters.get("requires_human_review")
    cur_rev = (
        "Human Review Only"
        if cur_rev_raw is True
        else ("Auto-Triaged Only" if cur_rev_raw is False else "ALL")
    )
    cur_cid = str(filters.get("customer_id")) if filters.get("customer_id") is not None else ""
    cur_assigned = str(filters.get("assigned_to") or "")
    cur_search = str(filters.get("search") or "")
    cur_limit = int(filters.get("limit") or UI_DEFAULT_PAGE_LIMIT)
    if cur_limit not in _PAGE_LIMIT_OPTIONS:
        cur_limit = UI_DEFAULT_PAGE_LIMIT

    with st.form(key=f"workbench_filter_form_{filter_version}", clear_on_submit=False):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        sel_status = r1c1.selectbox(
            "Status",
            options=status_options,
            index=status_options.index(cur_status) if cur_status in status_options else 0,
            key=f"{fkey}_status",
        )
        sel_prio = r1c2.selectbox(
            "Priority",
            options=prio_options,
            index=prio_options.index(cur_prio) if cur_prio in prio_options else 0,
            key=f"{fkey}_priority",
        )
        sel_dept = r1c3.selectbox(
            "Department",
            options=dept_options,
            index=dept_options.index(cur_dept) if cur_dept in dept_options else 0,
            key=f"{fkey}_department",
        )
        sel_sla = r1c4.selectbox(
            "Live SLA Status",
            options=sla_options,
            index=sla_options.index(cur_sla) if cur_sla in sla_options else 0,
            key=f"{fkey}_sla",
            help=(
                "Evaluated dynamically across the fetched ticket window (up to 200 rows)."
            ),
        )

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([1.4, 1, 1.3, 1.5, 0.9])
        sel_review = r2c1.selectbox(
            "Triage Review",
            options=review_options,
            index=review_options.index(cur_rev),
            key=f"{fkey}_review",
        )
        sel_cid = r2c2.text_input(
            "Customer ID",
            value=cur_cid,
            placeholder="e.g. 42",
            key=f"{fkey}_customer_id",
        )
        sel_assigned = r2c3.text_input(
            "Assigned To",
            value=cur_assigned,
            max_chars=120,
            placeholder="Agent name",
            key=f"{fkey}_assigned_to",
        )
        sel_search = r2c4.text_input(
            "Search (# / Subject)",
            value=cur_search,
            max_chars=120,
            placeholder="CS-10001 or keyword",
            key=f"{fkey}_search",
        )
        sel_limit = r2c5.selectbox(
            "Page Size",
            options=list(_PAGE_LIMIT_OPTIONS),
            index=_PAGE_LIMIT_OPTIONS.index(cur_limit),
            key=f"{fkey}_limit",
        )

        apply_filters = st.form_submit_button(
            "Apply Filters",
            type="primary",
            use_container_width=True,
        )

    if apply_filters:
        mapped_review: Optional[bool] = (
            True
            if sel_review == "Human Review Only"
            else (False if sel_review == "Auto-Triaged Only" else None)
        )
        next_filters = {
            "status": None if sel_status == "ALL" else sel_status,
            "priority": None if sel_prio == "ALL" else sel_prio,
            "department": None if sel_dept == "ALL" else sel_dept,
            "sla_status": None if sel_sla == "ALL" else sel_sla,
            "requires_human_review": mapped_review,
            "customer_id": sel_cid.strip() if sel_cid.strip() else None,
            "assigned_to": sel_assigned.strip() if sel_assigned.strip() else None,
            "search": sel_search.strip(),
            "limit": int(sel_limit),
            "offset": 0,  # Always reset offset to page 1 when filters or page size change
        }
        st.session_state["ui_workbench_filters"] = next_filters
        filters = next_filters

    built, filter_errors = build_ticket_filter_params(
        status=filters.get("status"),
        priority=filters.get("priority"),
        department=filters.get("department"),
        sla_status=filters.get("sla_status"),
        requires_human_review=filters.get("requires_human_review"),
        customer_id=filters.get("customer_id"),
        assigned_to=filters.get("assigned_to"),
        search=filters.get("search"),
        limit=filters.get("limit", UI_DEFAULT_PAGE_LIMIT),
        offset=filters.get("offset", 0),
        use_server_sla_filter=False,
    )
    if filter_errors:
        for err in filter_errors:
            st.error(err)
        return None

    factory = client_factory or get_api_client
    try:
        with st.spinner("Loading ticket queue..."):
            with factory() as client:
                list_payload = client.list_tickets(
                    **built["api_params"],
                    api_key=api_key,
                )
    except APIClientError as exc:
        st.error(_format_workbench_error(exc, action="load ticket queue"))
        return None

    total = int(list_payload.get("total") or 0)
    limit = int(built["api_params"]["limit"])
    offset = int(built["api_params"]["offset"])

    # Clamp pagination offset when deletions/mutations shrink total below current offset
    if total > 0 and offset >= total:
        clamped_offset = max(0, ((total - 1) // limit) * limit)
        if clamped_offset != offset:
            st.session_state["ui_workbench_filters"]["offset"] = clamped_offset
            st.rerun()

    raw_items = list_payload.get("items") or []
    live_sla_filter = built["live_sla_filter"]
    sorted_items = filter_and_sort_queue_items(raw_items, live_sla_filter=live_sla_filter)

    # Disclose 200-ticket fetched-window scope transparently
    if live_sla_filter is not None or total > len(raw_items):
        st.caption(
            f"Live SLA sorting/filtering applies only to the current fetched window "
            f"({len(sorted_items)} shown from {len(raw_items)} fetched tickets; "
            f"backend total={total}, max {MAX_PAGE_LIMIT} per request). "
            "Global DB-wide SLA sorting and exact live-filtered totals are not guaranteed "
            "when total exceeds the fetched window."
        )
    else:
        st.caption(
            f"Showing {len(sorted_items)} ticket(s) sorted by live SLA urgency "
            f"within fetched window (backend total={total})."
        )

    if not sorted_items:
        st.info("No tickets match the current queue filters.")
    else:
        selected_num = st.session_state.get("ui_selected_ticket")
        for row in sorted_items:
            t_num = str(row.get("ticket_number") or "")
            is_selected = selected_num == t_num
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns([1.4, 2.8, 1.8, 1.8, 1.1])
                c1.markdown(f"**{t_num}**")
                c1.caption(f"{row.get('status', 'OPEN')} · {row.get('department', 'UNKNOWN')}")

                c2.write(str(row.get("subject") or ""))
                c2.caption(
                    f"Assignee: {row.get('assigned_to') or 'Unassigned'} · "
                    f"{format_human_review_badge(bool(row.get('requires_human_review', False)))}"
                )

                c3.write(format_priority_badge_text(row.get("priority")))
                c4.write(
                    format_sla_badge_text(
                        row.get("sla_status"),
                        row.get("sla_resolution_deadline"),
                        status=row.get("status"),
                        resolved_at=row.get("resolved_at"),
                    )
                )

                btn_label = "Selected" if is_selected else "Inspect"
                if c5.button(
                    btn_label,
                    key=f"{fkey}_inspect_{t_num}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                ):
                    if st.session_state.get("ui_selected_ticket") != t_num:
                        st.session_state["ui_selected_ticket"] = t_num
                        st.session_state[_SELECTED_DETAIL_KEY] = None
                    st.rerun()

    # Pagination controls
    p_prev, p_info, p_next = st.columns([1, 2, 1])
    current_page = (offset // limit) + 1
    total_pages = max(1, (total + limit - 1) // limit) if total > 0 else 1
    with p_prev:
        if st.button(
            "Previous Page",
            key=f"{fkey}_prev_page",
            use_container_width=True,
            disabled=offset <= 0,
        ):
            st.session_state["ui_workbench_filters"]["offset"] = max(0, offset - limit)
            st.rerun()
    with p_info:
        start_idx = offset + 1 if raw_items else 0
        end_idx = offset + len(raw_items)
        st.caption(
            f"Page {current_page} of {total_pages} · Window rows {start_idx}–{end_idx} of {total}"
        )
    with p_next:
        has_next = bool(raw_items) and (offset + len(raw_items) < total)
        if st.button(
            "Next Page",
            key=f"{fkey}_next_page",
            use_container_width=True,
            disabled=not has_next,
        ):
            st.session_state["ui_workbench_filters"]["offset"] = offset + limit
            st.rerun()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": sorted_items,
    }


def render_ticket_detail_inspector(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render authenticated staff detail view (PII, ML, Dual SLA, Messages, Audit Trail)."""
    init_session_state()
    st.session_state.setdefault(_SELECTED_DETAIL_KEY, None)

    if not is_authenticated():
        st.warning("Staff authentication is required to inspect ticket details.")
        return None

    selected_ticket = st.session_state.get("ui_selected_ticket")
    if not selected_ticket:
        st.info(
            "Select a ticket from the queue above to inspect customer details, "
            "ML triage confidence, dual SLA timers, message history, and audit events."
        )
        return None

    api_key = st.session_state.get("ui_api_key") or None
    factory = client_factory or get_api_client

    try:
        with st.spinner(f"Loading ticket {selected_ticket}..."):
            with factory() as client:
                raw_detail = client.get_ticket(str(selected_ticket), api_key=api_key)
    except APINotFoundError:
        _clear_selected_ticket_state()
        st.warning(
            f"Ticket `{selected_ticket}` was not found (stale or removed). "
            "Selection has been cleared—please refresh the queue."
        )
        return None
    except APIClientError as exc:
        cached = st.session_state.get(_SELECTED_DETAIL_KEY)
        if isinstance(cached, Mapping) and cached.get("ticket_number") != selected_ticket:
            st.session_state[_SELECTED_DETAIL_KEY] = None
        st.error(_format_workbench_error(exc, action=f"load ticket {selected_ticket}"))
        return None

    st.session_state[_SELECTED_DETAIL_KEY] = raw_detail
    detail = format_ticket_detail_summary(raw_detail)

    with st.container(border=True):
        h1, h2, h3 = st.columns([4, 1, 1])
        with h1:
            st.subheader(f"{detail['ticket_number']} — {detail['subject']}")
            st.caption(
                f"Status: **{detail['status']}** · Department: **{detail['department']}** · "
                f"Priority: **{detail['priority_badge_text']}** · "
                f"Assigned To: **{detail['assigned_to']}**"
            )
        with h2:
            if st.button("Refresh Detail", key=f"wb_refresh_detail_{detail['ticket_number']}", use_container_width=True):
                st.rerun()
        with h3:
            if st.button("Clear Selection", key=f"wb_clear_detail_{detail['ticket_number']}", use_container_width=True):
                _clear_selected_ticket_state()
                st.rerun()

        st.markdown("**Customer Description**")
        st.text(detail["description"])

        meta_col, ml_col = st.columns(2)
        with meta_col:
            with st.container(border=True):
                st.markdown("**Customer Information (Staff Only)**")
                st.write(f"Name: {detail['customer']['name']}")
                st.write(f"Email: {detail['customer']['email'] or '—'}")
                st.write(f"Phone: {detail['customer']['phone']}")
                st.caption(
                    f"Channel: {detail['channel']} · Created: {detail['created_at_display']} · "
                    f"Updated: {detail['updated_at_display']}"
                )

        with ml_col:
            with st.container(border=True):
                st.markdown("**ML Classification & Confidence**")
                ml = detail["ml"]
                st.write(
                    f"Category: **{ml['predicted_category']}** "
                    f"({ml['category_confidence_pct']} confidence)"
                )
                st.write(
                    f"Predicted Priority: **{ml['predicted_priority']}** "
                    f"({ml['priority_confidence_pct']} confidence)"
                )
                if detail["priority_override"]:
                    st.write(f"Priority Override Active: **{detail['priority_override']}**")
                st.write(ml["review_badge_text"])
                if ml["inference_latency_ms"] is not None:
                    st.caption(f"Inference Latency: {float(ml['inference_latency_ms']):.2f} ms")

        dual_sla = detail["dual_sla"]
        resp_sla = dual_sla["response"]
        res_sla = dual_sla["resolution"]
        sla_c1, sla_c2 = st.columns(2)
        with sla_c1:
            with st.container(border=True):
                st.markdown("**First Response SLA**")
                st.markdown(
                    render_sla_badge_html(
                        resp_sla["status"],
                        raw_detail.get("sla_response_deadline"),
                        status="RESOLVED" if resp_sla["frozen"] else detail["status"],
                        resolved_at=raw_detail.get("first_responded_at"),
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Deadline: {resp_sla['deadline_display']} · "
                    f"First Responded: {resp_sla['responded_at_display']} · "
                    f"Frozen: {'Yes' if resp_sla['frozen'] else 'No'}"
                )
        with sla_c2:
            with st.container(border=True):
                st.markdown("**Resolution SLA**")
                st.markdown(
                    render_sla_badge_html(
                        res_sla["status"],
                        raw_detail.get("sla_resolution_deadline"),
                        status=detail["status"],
                        resolved_at=raw_detail.get("resolved_at"),
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Deadline: {res_sla['deadline_display']} · "
                    f"Resolved: {res_sla['resolved_at_display']} · "
                    f"Frozen: {'Yes' if res_sla['frozen'] else 'No'}"
                )

        msg_tab, audit_tab = st.tabs(["Conversation Thread", "Audit Trail (ADR 0007)"])
        with msg_tab:
            messages = detail["timeline"]["messages"]
            if not messages:
                st.caption("No conversation messages recorded yet.")
            else:
                for msg in messages:
                    with st.container(border=True):
                        st.caption(f"**{msg['sender_type']}** · {msg['created_at_display']}")
                        st.text(msg["message_body"])

        with audit_tab:
            events = detail["timeline"]["events"]
            if not events:
                st.caption("No audit events recorded yet.")
            else:
                for ev in events:
                    with st.container(border=True):
                        st.caption(
                            f"**{ev['event_type']}** · By `{ev['triggered_by']}` · "
                            f"{ev['created_at_display']}"
                        )
                        st.write(f"{ev['old_value']} → {ev['new_value']}")
                        if ev["notes"]:
                            st.text(ev["notes"])

    st.divider()
    render_llm_assistant_and_reply_panel(raw_detail, client_factory=factory)
    st.divider()
    render_lifecycle_actions_panel(raw_detail, client_factory=factory)
    return detail


def _ensure_ticket_dict(key: str) -> dict[str, Any]:
    existing = st.session_state.get(key)
    if not isinstance(existing, dict):
        existing = {}
        st.session_state[key] = existing
    return existing


def render_llm_assistant_and_reply_panel(
    raw_detail: Mapping[str, Any],
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render SLA-aware AI Summary Assistant and Human-Approved Reply Drafter (Step 7.4.3)."""
    init_session_state()
    if not is_authenticated():
        st.warning("Staff authentication is required to access AI drafting and replies.")
        return None

    if not isinstance(raw_detail, Mapping):
        return None
    ticket_number = str(raw_detail.get("ticket_number") or "").strip().upper()
    if not ticket_number:
        return None

    ticket_status = str(raw_detail.get("status") or "OPEN").strip().upper()
    caps = get_ticket_action_capabilities(
        ticket_status,
        is_supervisor=is_supervisor_view(),
    )
    can_summarize = bool(caps["summarize"]["allowed"])
    can_reply = bool(caps["reply"]["allowed"])

    api_key = st.session_state.get("ui_api_key") or None
    factory = client_factory or get_api_client

    llm_results_map = _ensure_ticket_dict(_LLM_RESULTS_KEY)
    last_ai_map = _ensure_ticket_dict(_LAST_AI_REPLIES_KEY)
    pending_replace_map = _ensure_ticket_dict(_PENDING_REPLACE_KEY)
    llm_inflight_map = _ensure_ticket_dict(_LLM_INFLIGHT_KEY)
    reply_inflight_map = _ensure_ticket_dict(_REPLY_INFLIGHT_KEY)
    reply_versions = _ensure_ticket_dict(_REPLY_VERSION_KEY)
    reply_consumed_map = _ensure_ticket_dict(_REPLY_CONSUMED_VERSION_KEY)
    reply_receipts = _ensure_ticket_dict(_LAST_REPLY_RECEIPT_KEY)

    reply_version = int(reply_versions.get(ticket_number, 0))
    editor_key = f"workbench_reply_editor_{ticket_number}_v{reply_version}"
    approve_key = f"workbench_reply_approve_{ticket_number}_v{reply_version}"

    if editor_key in st.session_state and isinstance(st.session_state[editor_key], str):
        live_draft_text = st.session_state[editor_key]
    else:
        live_draft_text = get_ticket_draft(ticket_number, "")

    llm_in_flight = bool(llm_inflight_map.get(ticket_number, False))
    reply_in_flight = bool(reply_inflight_map.get(ticket_number, False))

    with st.container(border=True):
        st.subheader("AI Assistant & Human-Approved Reply")
        st.caption(
            "Human-in-the-Loop workflow (ADR 0004): AI drafts are suggestions only "
            "and are never sent automatically."
        )

        btn_c1, btn_c2 = st.columns(2)
        gen_clicked = btn_c1.button(
            "Generate AI Summary",
            key=f"wb_gen_llm_{ticket_number}",
            use_container_width=True,
            disabled=llm_in_flight or not can_summarize,
        )
        regen_clicked = btn_c2.button(
            "Regenerate Summary",
            key=f"wb_regen_llm_{ticket_number}",
            use_container_width=True,
            disabled=llm_in_flight or not can_summarize,
        )

        if gen_clicked or regen_clicked:
            force_regen = bool(regen_clicked)
            if bool(llm_inflight_map.get(ticket_number, False)):
                st.warning(
                    f"AI summarization is already in progress for {ticket_number}. Please wait."
                )
            else:
                set_ticket_draft(ticket_number, live_draft_text)
                llm_inflight_map[ticket_number] = True
                try:
                    spinner_msg = (
                        f"Regenerating fresh SLA-aware summary for {ticket_number}..."
                        if force_regen
                        else f"Loading SLA-aware summary for {ticket_number}..."
                    )
                    with st.spinner(spinner_msg):
                        with factory() as client:
                            raw_llm = client.summarize_ticket(
                                ticket_number,
                                force_regenerate=force_regen,
                                api_key=api_key,
                            )
                except APIClientError as exc:
                    set_ticket_draft(ticket_number, live_draft_text)
                    st.error(
                        _format_workbench_error(exc, action=f"summarize ticket {ticket_number}")
                    )
                else:
                    formatted_llm = format_llm_summary_result(raw_llm)
                    llm_results_map[ticket_number] = formatted_llm
                    previous_ai_reply = last_ai_map.get(ticket_number)
                    resolution = resolve_generated_draft_application(
                        current_draft=live_draft_text,
                        last_generated_reply=previous_ai_reply,
                        incoming_suggested_reply=formatted_llm["suggested_reply"],
                    )
                    last_ai_map[ticket_number] = formatted_llm["suggested_reply"]
                    if resolution["needs_confirmation"]:
                        set_ticket_draft(ticket_number, live_draft_text)
                        pending_replace_map[ticket_number] = resolution["pending_suggested_reply"]
                    else:
                        set_ticket_draft(ticket_number, resolution["draft_text"])
                        pending_replace_map.pop(ticket_number, None)
                        reply_versions[ticket_number] = reply_version + 1
                        st.session_state.pop(editor_key, None)
                        st.session_state.pop(approve_key, None)
                    llm_inflight_map[ticket_number] = False
                    st.rerun()
                finally:
                    llm_inflight_map[ticket_number] = False

        llm_result = llm_results_map.get(ticket_number)
        if isinstance(llm_result, Mapping):
            banner = str(llm_result.get("urgency_banner") or "")
            banner_upper = banner.upper()
            if "BREACH" in banner_upper or "APPROACH" in banner_upper or "HUMAN REVIEW" in banner_upper:
                st.warning(banner)
            else:
                st.info(banner)

            target_h = llm_result.get("sla_target_hours")
            target_text = f"{target_h}h" if target_h is not None else "N/A"
            st.caption(
                f"Source: **{llm_result.get('source_label', 'AI Draft')}** "
                f"(`{llm_result.get('source', 'unknown')}`) · "
                f"Model: `{llm_result.get('model_used', 'unknown')}` · "
                f"Resolution SLA Target: **{target_text}** "
                f"(Deadline: {llm_result.get('sla_deadline_display', 'N/A')})"
            )

            s_col, a_col = st.columns(2)
            with s_col:
                with st.container(border=True):
                    st.markdown("**2-Sentence Summary**")
                    st.text(str(llm_result.get("summary") or ""))
            with a_col:
                with st.container(border=True):
                    st.markdown("**Suggested Next Action**")
                    st.text(str(llm_result.get("suggested_action") or ""))

            with st.expander("View AI Suggested Reply Reference", expanded=False):
                st.text(str(llm_result.get("suggested_reply") or ""))
        else:
            saved_summary = raw_detail.get("llm_summary")
            saved_reply = raw_detail.get("suggested_response")
            if saved_summary or saved_reply:
                st.caption(
                    "Previously saved summary/draft exists on this ticket. "
                    "Click **Generate AI Summary** to load the live SLA urgency banner & action, "
                    "or **Regenerate Summary** to create a fresh draft."
                )
                with st.expander("View Saved Summary & Suggested Reply on Ticket", expanded=False):
                    if saved_summary:
                        st.markdown("**Saved Summary**")
                        st.text(str(saved_summary))
                    if saved_reply:
                        st.markdown("**Saved Suggested Reply**")
                        st.text(str(saved_reply))

        pending_reply = pending_replace_map.get(ticket_number)
        if isinstance(pending_reply, str) and pending_reply.strip():
            with st.container(border=True):
                st.warning(
                    "Unsent manual draft edits detected. Replace your current draft "
                    "with the newly generated AI suggestion?"
                )
                rep_c1, rep_c2 = st.columns(2)
                if rep_c1.button(
                    "Replace Draft with AI Suggestion",
                    key=f"wb_confirm_replace_{ticket_number}",
                    use_container_width=True,
                ):
                    set_ticket_draft(ticket_number, pending_reply)
                    last_ai_map[ticket_number] = pending_reply
                    pending_replace_map.pop(ticket_number, None)
                    reply_versions[ticket_number] = reply_version + 1
                    st.session_state.pop(editor_key, None)
                    st.session_state.pop(approve_key, None)
                    st.rerun()
                if rep_c2.button(
                    "Keep My Manual Draft",
                    key=f"wb_keep_draft_{ticket_number}",
                    use_container_width=True,
                ):
                    pending_replace_map.pop(ticket_number, None)
                    st.rerun()

        st.divider()
        last_receipt = reply_receipts.get(ticket_number)
        if isinstance(last_receipt, Mapping):
            st.success(
                f"Reply sent for **{ticket_number}**. Status: **{last_receipt.get('status', 'IN_PROGRESS')}** · "
                f"Assigned To: **{last_receipt.get('assigned_to', 'STAFF')}** · "
                f"First Response SLA: **{last_receipt.get('response_sla_status', 'ON_TRACK')}** "
                f"(Frozen: {'Yes' if last_receipt.get('response_sla_frozen') else 'No'})"
            )

        if is_draft_dirty(live_draft_text, last_ai_map.get(ticket_number)):
            st.caption("Draft status: Unsent manual edits (protected against automatic overwrite).")

        reply_text = st.text_area(
            "Reply Draft (Human Review Required)",
            value=get_ticket_draft(ticket_number, ""),
            max_chars=10000,
            height=160,
            key=editor_key,
            placeholder="Generate an AI draft above or compose a manual reply for customer review...",
        )
        if reply_text:
            set_ticket_draft(ticket_number, reply_text)
        else:
            clear_ticket_draft(ticket_number)

        if not can_reply:
            st.info(
                f"Replies are disabled while ticket status is **{ticket_status}** "
                "(backend returns 409 Conflict)."
            )

        human_approved = st.checkbox(
            "I have reviewed and approved this reply for sending to the customer.",
            key=approve_key,
            disabled=not can_reply or reply_in_flight,
        )

        send_clicked = st.button(
            "Send Approved Reply",
            key=f"wb_send_reply_{ticket_number}",
            type="primary",
            use_container_width=True,
            disabled=not can_reply or reply_in_flight or not human_approved,
        )

        if send_clicked:
            if (
                bool(reply_inflight_map.get(ticket_number, False))
                or reply_consumed_map.get(ticket_number) == reply_version
            ):
                st.warning(
                    f"Duplicate reply submission prevented for {ticket_number}. Please wait."
                )
            elif not human_approved:
                st.warning("Explicit human approval is required before sending a reply.")
            else:
                validated, validation_errors = validate_reply_inputs(message_body=reply_text)
                if validation_errors:
                    for err in validation_errors:
                        st.error(err)
                else:
                    reply_inflight_map[ticket_number] = True
                    try:
                        with st.spinner(f"Sending approved reply for {ticket_number}..."):
                            with factory() as client:
                                updated_ticket = client.post_agent_reply(
                                    ticket_number,
                                    message_body=validated["message_body"],
                                    api_key=api_key,
                                )
                    except APIClientError as exc:
                        set_ticket_draft(ticket_number, reply_text)
                        st.error(
                            _format_workbench_error(exc, action=f"send reply to {ticket_number}")
                        )
                    else:
                        clear_ticket_draft(ticket_number)
                        last_ai_map.pop(ticket_number, None)
                        pending_replace_map.pop(ticket_number, None)
                        reply_consumed_map[ticket_number] = reply_version
                        reply_versions[ticket_number] = reply_version + 1
                        reply_receipts[ticket_number] = {
                            "status": str(updated_ticket.get("status") or "IN_PROGRESS").upper(),
                            "assigned_to": str(updated_ticket.get("assigned_to") or "STAFF"),
                            "response_sla_status": str(
                                updated_ticket.get("response_sla_status") or "ON_TRACK"
                            ).upper(),
                            "response_sla_frozen": bool(
                                updated_ticket.get("response_sla_frozen", True)
                            ),
                        }
                        st.session_state[_SELECTED_DETAIL_KEY] = updated_ticket
                        st.session_state.pop(editor_key, None)
                        st.session_state.pop(approve_key, None)
                        reply_inflight_map[ticket_number] = False
                        st.rerun()
                    finally:
                        reply_inflight_map[ticket_number] = False

    return {
        "ticket_number": ticket_number,
        "llm_result": dict(llm_result) if isinstance(llm_result, Mapping) else None,
        "draft_text": reply_text,
        "can_summarize": can_summarize,
        "can_reply": can_reply,
        "pending_replace": bool(pending_replace_map.get(ticket_number)),
    }


def _execute_lifecycle_mutation(
    *,
    action: str,
    action_label: str,
    ticket_number: str,
    ver: int,
    confirmed: bool,
    validation_errors: list[str],
    api_call: Callable[[SupportAPIClient], dict[str, Any]],
    factory: Callable[[], SupportAPIClient],
    widget_keys_to_clear: tuple[str, ...],
) -> None:
    """Run duplicate-guarded lifecycle REST call, store receipt, and refresh on success."""
    inflight_map = _ensure_ticket_dict(_LIFECYCLE_INFLIGHT_KEY)
    version_map = _ensure_ticket_dict(_LIFECYCLE_VERSION_KEY)
    consumed_map = _ensure_ticket_dict(_LIFECYCLE_CONSUMED_VERSION_KEY)
    receipt_map = _ensure_ticket_dict(_LAST_LIFECYCLE_RECEIPT_KEY)
    state_key = f"{ticket_number}:{action}"

    if bool(inflight_map.get(state_key, False)) or consumed_map.get(state_key) == ver:
        st.warning(f"Duplicate {action_label} submission prevented for {ticket_number}. Please wait.")
        return
    if not confirmed:
        st.warning(f"Explicit confirmation is required before executing {action_label}.")
        return
    if validation_errors:
        for err in validation_errors:
            st.error(err)
        return

    inflight_map[state_key] = True
    try:
        with st.spinner(f"Applying {action_label} for {ticket_number}..."):
            with factory() as client:
                updated_ticket = api_call(client)
    except APIClientError as exc:
        st.error(_format_workbench_error(exc, action=f"{action} ticket {ticket_number}"))
    else:
        receipt = format_lifecycle_action_receipt(action, updated_ticket)
        receipt_map[ticket_number] = receipt
        consumed_map[state_key] = ver
        version_map[state_key] = ver + 1
        st.session_state[_SELECTED_DETAIL_KEY] = updated_ticket
        for wkey in widget_keys_to_clear:
            st.session_state.pop(wkey, None)
        inflight_map[state_key] = False
        st.rerun()
    finally:
        inflight_map[state_key] = False


def render_lifecycle_actions_panel(
    raw_detail: Mapping[str, Any],
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> Optional[dict[str, Any]]:
    """Render authenticated Staff Lifecycle Actions UI: Escalate, Resolve, Close (Step 7.4.4.2)."""
    init_session_state()
    if not is_authenticated():
        st.warning("Staff authentication is required to perform lifecycle actions.")
        return None

    if not isinstance(raw_detail, Mapping):
        return None
    ticket_number = str(raw_detail.get("ticket_number") or "").strip().upper()
    if not ticket_number:
        return None

    ticket_status = str(raw_detail.get("status") or "OPEN").strip().upper()
    current_priority = str(raw_detail.get("priority") or "MEDIUM").strip().upper()
    is_supervisor = is_supervisor_view()
    caps = get_ticket_action_capabilities(
        ticket_status,
        is_supervisor=is_supervisor,
    )
    meta = get_lifecycle_action_metadata()

    api_key = st.session_state.get("ui_api_key") or None
    factory = client_factory or get_api_client

    inflight_map = _ensure_ticket_dict(_LIFECYCLE_INFLIGHT_KEY)
    version_map = _ensure_ticket_dict(_LIFECYCLE_VERSION_KEY)
    receipt_map = _ensure_ticket_dict(_LAST_LIFECYCLE_RECEIPT_KEY)

    with st.container(border=True):
        st.subheader("Ticket Lifecycle Actions")
        st.caption(
            "Staff actions update ticket state via REST API and record immutable ADR 0007 audit events."
        )

        last_receipt = receipt_map.get(ticket_number)
        if isinstance(last_receipt, Mapping):
            res_sla_frozen = "Yes" if last_receipt.get("resolution_sla_frozen") else "No"
            resp_sla_frozen = "Yes" if last_receipt.get("response_sla_frozen") else "No"
            latest_ev = last_receipt.get("latest_event_summary")
            ev_suffix = f" · Audit: {latest_ev}" if latest_ev else ""
            st.success(
                f"{last_receipt.get('action_title', 'Lifecycle Action')} succeeded for "
                f"**{ticket_number}** — Status: **{last_receipt.get('status')}** · "
                f"Priority: **{last_receipt.get('priority')}** · "
                f"Assignee: **{last_receipt.get('assigned_to')}** · "
                f"Response SLA: {last_receipt.get('response_sla_status')} (Frozen: {resp_sla_frozen}) · "
                f"Resolution SLA: {last_receipt.get('resolution_sla_status')} (Frozen: {res_sla_frozen})"
                f"{ev_suffix}"
            )

        esc_tab, res_tab, close_tab = st.tabs(
            ["Escalate Ticket", "Resolve Ticket", "Close Ticket"]
        )

        # ------------------------------------------------------------------
        # A. Escalate (Active states including re-escalation; Supervisor priority option)
        # ------------------------------------------------------------------
        with esc_tab:
            esc_ver = int(version_map.get(f"{ticket_number}:escalate", 0))
            esc_inflight = bool(inflight_map.get(f"{ticket_number}:escalate", False))
            esc_allowed = bool(caps["escalate"]["allowed"])
            esc_prio_allowed = is_supervisor and bool(caps["escalate_with_priority"]["allowed"])
            esc_meta = meta["escalate"]

            esc_options = build_escalate_priority_options(
                current_priority,
                allow_priority_change=is_supervisor,
            )
            esc_reason_key = f"workbench_lifecycle_escalate_reason_{ticket_number}_v{esc_ver}"
            esc_prio_key = f"workbench_lifecycle_escalate_priority_{ticket_number}_v{esc_ver}"
            esc_confirm_key = f"workbench_lifecycle_escalate_confirm_{ticket_number}_v{esc_ver}"

            if is_supervisor:
                selected_opt = st.selectbox(
                    "Optional Priority Change (Supervisor Only)",
                    options=esc_options,
                    index=0,
                    format_func=lambda opt: str(opt.get("label") or ""),
                    key=esc_prio_key,
                    disabled=not esc_prio_allowed or esc_inflight,
                )
                selected_esc_priority = (
                    selected_opt.get("value") if isinstance(selected_opt, Mapping) else None
                )
            else:
                selected_esc_priority = esc_options[0]["value"]  # Strictly None for Agent view
                st.caption(f"Priority Handling: **{esc_options[0]['label']}**")

            st.warning(esc_meta["warning_text"])
            if not esc_allowed:
                st.info(
                    f"Escalation is disabled while ticket status is **{ticket_status}** "
                    "(backend returns 409 Conflict)."
                )

            esc_reason = st.text_area(
                "Escalation Reason *",
                value="",
                max_chars=1000,
                height=100,
                key=esc_reason_key,
                disabled=not esc_allowed or esc_inflight,
                placeholder="Explain why this active ticket requires escalation (1–1000 chars)...",
            )
            esc_confirmed = st.checkbox(
                esc_meta["confirmation_label"],
                key=esc_confirm_key,
                disabled=not esc_allowed or esc_inflight,
            )
            if st.button(
                esc_meta["button_label"],
                key=f"workbench_lifecycle_escalate_submit_{ticket_number}_v{esc_ver}",
                type="secondary",
                use_container_width=True,
                disabled=not esc_allowed or esc_inflight or not esc_confirmed,
            ):
                validated_esc, esc_errors = validate_escalate_inputs(
                    reason=esc_reason,
                    new_priority=selected_esc_priority,
                    allow_priority_change=is_supervisor,
                )
                payload_new_priority = (
                    validated_esc["new_priority"] if is_supervisor else None
                )
                clear_keys = (
                    (esc_reason_key, esc_prio_key, esc_confirm_key)
                    if is_supervisor
                    else (esc_reason_key, esc_confirm_key)
                )
                _execute_lifecycle_mutation(
                    action="escalate",
                    action_label=esc_meta["title"],
                    ticket_number=ticket_number,
                    ver=esc_ver,
                    confirmed=esc_confirmed,
                    validation_errors=esc_errors,
                    api_call=lambda c: c.escalate_ticket(
                        ticket_number,
                        reason=validated_esc["reason"],
                        new_priority=payload_new_priority,
                        api_key=api_key,
                    ),
                    factory=factory,
                    widget_keys_to_clear=clear_keys,
                )

        # ------------------------------------------------------------------
        # B. Resolve (Active states; locks resolved_at & freezes Resolution SLA)
        # ------------------------------------------------------------------
        with res_tab:
            res_ver = int(version_map.get(f"{ticket_number}:resolve", 0))
            res_inflight = bool(inflight_map.get(f"{ticket_number}:resolve", False))
            res_allowed = bool(caps["resolve"]["allowed"])
            res_meta = meta["resolve"]

            st.warning(res_meta["warning_text"])
            if not res_allowed:
                st.info(
                    f"Resolution is disabled while ticket status is **{ticket_status}** "
                    "(backend returns 409 Conflict)."
                )

            res_note_key = f"workbench_lifecycle_resolve_note_{ticket_number}_v{res_ver}"
            res_confirm_key = f"workbench_lifecycle_resolve_confirm_{ticket_number}_v{res_ver}"
            res_note = st.text_area(
                "Resolution Note (optional)",
                value="",
                max_chars=2000,
                height=100,
                key=res_note_key,
                disabled=not res_allowed or res_inflight,
                placeholder="Optional summary of fix or resolution steps (max 2000 chars)...",
            )
            res_confirmed = st.checkbox(
                res_meta["confirmation_label"],
                key=res_confirm_key,
                disabled=not res_allowed or res_inflight,
            )
            if st.button(
                res_meta["button_label"],
                key=f"workbench_lifecycle_resolve_submit_{ticket_number}_v{res_ver}",
                type="primary",
                use_container_width=True,
                disabled=not res_allowed or res_inflight or not res_confirmed,
            ):
                validated_res, res_errors = validate_resolve_inputs(
                    resolution_note=res_note
                )
                _execute_lifecycle_mutation(
                    action="resolve",
                    action_label=res_meta["title"],
                    ticket_number=ticket_number,
                    ver=res_ver,
                    confirmed=res_confirmed,
                    validation_errors=res_errors,
                    api_call=lambda c: c.resolve_ticket(
                        ticket_number,
                        resolution_note=validated_res["resolution_note"],
                        api_key=api_key,
                    ),
                    factory=factory,
                    widget_keys_to_clear=(res_note_key, res_confirm_key),
                )

        # ------------------------------------------------------------------
        # C. Close (Permitted strictly from RESOLVED)
        # ------------------------------------------------------------------
        with close_tab:
            cls_ver = int(version_map.get(f"{ticket_number}:close", 0))
            cls_inflight = bool(inflight_map.get(f"{ticket_number}:close", False))
            cls_allowed = bool(caps["close"]["allowed"])
            cls_meta = meta["close"]

            st.warning(cls_meta["warning_text"])
            if not cls_allowed:
                st.info(
                    f"Close is disabled while ticket status is **{ticket_status}** "
                    "(only RESOLVED tickets may be closed; backend returns 409 Conflict)."
                )

            cls_notes_key = f"workbench_lifecycle_close_notes_{ticket_number}_v{cls_ver}"
            cls_confirm_key = f"workbench_lifecycle_close_confirm_{ticket_number}_v{cls_ver}"
            cls_notes = st.text_area(
                "Closing Notes (optional)",
                value="",
                max_chars=1000,
                height=100,
                key=cls_notes_key,
                disabled=not cls_allowed or cls_inflight,
                placeholder="Optional confirmation notes before closing this ticket (max 1000 chars)...",
            )
            cls_confirmed = st.checkbox(
                cls_meta["confirmation_label"],
                key=cls_confirm_key,
                disabled=not cls_allowed or cls_inflight,
            )
            if st.button(
                cls_meta["button_label"],
                key=f"workbench_lifecycle_close_submit_{ticket_number}_v{cls_ver}",
                type="secondary",
                use_container_width=True,
                disabled=not cls_allowed or cls_inflight or not cls_confirmed,
            ):
                validated_cls, cls_errors = validate_close_inputs(notes=cls_notes)
                _execute_lifecycle_mutation(
                    action="close",
                    action_label=cls_meta["title"],
                    ticket_number=ticket_number,
                    ver=cls_ver,
                    confirmed=cls_confirmed,
                    validation_errors=cls_errors,
                    api_call=lambda c: c.close_ticket(
                        ticket_number,
                        notes=validated_cls["notes"],
                        api_key=api_key,
                    ),
                    factory=factory,
                    widget_keys_to_clear=(cls_notes_key, cls_confirm_key),
                )

        # ------------------------------------------------------------------
        # Supervisor-Only Controls: Assign Agent & Priority Override (Step 7.4.4.3)
        # ------------------------------------------------------------------
        assign_allowed = bool(caps["assign"]["allowed"])
        prio_allowed = bool(caps["priority_override"]["allowed"])
        st.divider()
        if not is_supervisor:
            st.info(
                "Supervisor-only controls (Assign Agent, Priority Override, and "
                "Escalation Priority Changes) require an authenticated Supervisor role "
                "(enforced server-side with HTTP 403 Forbidden)."
            )
        else:
            st.markdown("**Supervisor Controls (Backend RBAC Authoritative)**")
            assign_tab, prio_tab = st.tabs(["Assign Agent", "Priority Override"])

            with assign_tab:
                assign_ver = int(version_map.get(f"{ticket_number}:assign", 0))
                assign_inflight = bool(inflight_map.get(f"{ticket_number}:assign", False))
                assign_meta = meta["assign"]

                st.warning(assign_meta["warning_text"])
                if not assign_allowed:
                    st.info(
                        f"Assignment is disabled while ticket status is **{ticket_status}** "
                        "(backend returns 409 Conflict)."
                    )

                assign_agent_key = (
                    f"workbench_lifecycle_assign_agent_{ticket_number}_v{assign_ver}"
                )
                assign_notes_key = (
                    f"workbench_lifecycle_assign_notes_{ticket_number}_v{assign_ver}"
                )
                assign_confirm_key = (
                    f"workbench_lifecycle_assign_confirm_{ticket_number}_v{assign_ver}"
                )

                agent_input = st.text_input(
                    "Assign To Agent *",
                    value="",
                    max_chars=120,
                    key=assign_agent_key,
                    disabled=not assign_allowed or assign_inflight,
                    placeholder="Target agent identifier or name (1–120 chars)",
                )
                assign_notes = st.text_area(
                    "Assignment Notes (optional)",
                    value="",
                    max_chars=1000,
                    height=90,
                    key=assign_notes_key,
                    disabled=not assign_allowed or assign_inflight,
                    placeholder="Optional routing or handoff context (max 1000 chars)...",
                )
                assign_confirmed = st.checkbox(
                    assign_meta["confirmation_label"],
                    key=assign_confirm_key,
                    disabled=not assign_allowed or assign_inflight,
                )
                if st.button(
                    assign_meta["button_label"],
                    key=f"workbench_lifecycle_assign_submit_{ticket_number}_v{assign_ver}",
                    type="primary",
                    use_container_width=True,
                    disabled=not assign_allowed or assign_inflight or not assign_confirmed,
                ):
                    validated_assign, assign_errors = validate_assign_inputs(
                        agent_name=agent_input,
                        notes=assign_notes,
                        allow_supervisor=is_supervisor,
                    )
                    _execute_lifecycle_mutation(
                        action="assign",
                        action_label=assign_meta["title"],
                        ticket_number=ticket_number,
                        ver=assign_ver,
                        confirmed=assign_confirmed,
                        validation_errors=assign_errors,
                        api_call=lambda c: c.assign_ticket(
                            ticket_number,
                            agent_name=validated_assign["agent_name"],
                            notes=validated_assign["notes"],
                            api_key=api_key,
                        ),
                        factory=factory,
                        widget_keys_to_clear=(
                            assign_agent_key,
                            assign_notes_key,
                            assign_confirm_key,
                        ),
                    )

            with prio_tab:
                prio_ver = int(version_map.get(f"{ticket_number}:priority_override", 0))
                prio_inflight = bool(
                    inflight_map.get(f"{ticket_number}:priority_override", False)
                )
                prio_meta = meta["priority_override"]

                st.warning(prio_meta["warning_text"])
                if not prio_allowed:
                    st.info(
                        f"Priority override is disabled while ticket status is **{ticket_status}** "
                        "(backend returns 409 Conflict)."
                    )

                prio_select_key = (
                    f"workbench_lifecycle_priority_value_{ticket_number}_v{prio_ver}"
                )
                prio_reason_key = (
                    f"workbench_lifecycle_priority_reason_{ticket_number}_v{prio_ver}"
                )
                prio_confirm_key = (
                    f"workbench_lifecycle_priority_confirm_{ticket_number}_v{prio_ver}"
                )

                default_prio_idx = (
                    WORKBENCH_PRIORITY_OPTIONS.index(current_priority)
                    if current_priority in WORKBENCH_PRIORITY_OPTIONS
                    else 0
                )
                chosen_priority = st.selectbox(
                    "New Priority *",
                    options=list(WORKBENCH_PRIORITY_OPTIONS),
                    index=default_prio_idx,
                    key=prio_select_key,
                    disabled=not prio_allowed or prio_inflight,
                )
                prio_reason = st.text_area(
                    "Override Reason (optional)",
                    value="",
                    max_chars=1000,
                    height=90,
                    key=prio_reason_key,
                    disabled=not prio_allowed or prio_inflight,
                    placeholder="Optional business justification for priority override (max 1000 chars)...",
                )
                prio_confirmed = st.checkbox(
                    prio_meta["confirmation_label"],
                    key=prio_confirm_key,
                    disabled=not prio_allowed or prio_inflight,
                )
                if st.button(
                    prio_meta["button_label"],
                    key=f"workbench_lifecycle_priority_submit_{ticket_number}_v{prio_ver}",
                    type="primary",
                    use_container_width=True,
                    disabled=not prio_allowed or prio_inflight or not prio_confirmed,
                ):
                    validated_prio, prio_errors = validate_priority_override_inputs(
                        new_priority=chosen_priority,
                        reason=prio_reason,
                        allow_supervisor=is_supervisor,
                    )
                    _execute_lifecycle_mutation(
                        action="priority_override",
                        action_label=prio_meta["title"],
                        ticket_number=ticket_number,
                        ver=prio_ver,
                        confirmed=prio_confirmed,
                        validation_errors=prio_errors,
                        api_call=lambda c: c.override_priority(
                            ticket_number,
                            new_priority=validated_prio["new_priority"],
                            reason=validated_prio["reason"],
                            api_key=api_key,
                        ),
                        factory=factory,
                        widget_keys_to_clear=(
                            prio_select_key,
                            prio_reason_key,
                            prio_confirm_key,
                        ),
                    )

    return {
        "ticket_number": ticket_number,
        "is_supervisor": is_supervisor,
        "can_assign": assign_allowed,
        "can_priority_override": prio_allowed,
        "can_escalate": esc_allowed,
        "can_escalate_with_priority": bool(caps["escalate_with_priority"]["allowed"]),
        "can_resolve": res_allowed,
        "can_close": cls_allowed,
        "last_receipt": dict(last_receipt) if isinstance(last_receipt, Mapping) else None,
    }


def render_agent_workbench_view(
    *,
    client_factory: Optional[Callable[[], SupportAPIClient]] = None,
) -> dict[str, Any]:
    """Composite Step 7.4.2–7.4.4.2 view combining Queue, Detail Inspector, HITL Reply & Staff Lifecycle."""
    queue_result = render_workbench_queue(client_factory=client_factory)
    st.divider()
    detail_result = render_ticket_detail_inspector(client_factory=client_factory)
    return {"queue": queue_result, "detail": detail_result}
