"""
Salesforce integration tools for the AI Sales Lead Bot.

Provides async-friendly wrappers around ``simple_salesforce`` to create
Lead and Task records.  Authentication supports two flows:

1. **Username-Password Flow** — uses SF_USERNAME + SF_PASSWORD +
   SF_SECURITY_TOKEN.  Simplest for development.
2. **Client Credentials Flow** — uses SF_CLIENT_ID + SF_CLIENT_SECRET
   with a Connected App configured for server-to-server OAuth.
   Preferred for production (no user interaction required).

The module maintains a singleton ``Salesforce`` client that is lazily
initialised on first use and cached for the process lifetime.

Usage::

    from app.tools.salesforce import create_lead, create_transcript_task

    lead_id = await create_lead(
        lead_data={"last_name": "Chen", "email": "s@acme.com", "company": "Acme"},
        qualification_data={"budget_range": "$10K-$50K", "pain_points": ["slow CRM"]},
        lead_score=72,
        description="Prospect is looking for a CRM replacement...",
    )

    task_id = await create_transcript_task(
        lead_id=lead_id,
        transcript="Visitor: Hi...\nAlex: Welcome!...",
    )
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date
from functools import lru_cache, partial
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Salesforce client singleton
# ---------------------------------------------------------------------------

def _sf_session(timeout: float) -> Any:
    """
    The HTTP session for the Salesforce data calls, with a timeout on each.

    simple_salesforce sets none, so a call that hangs would never fail: no
    failed-write alert, and the visitor's next messages would wait behind it.
    """
    import requests

    session: Any = requests.Session()
    session.request = partial(session.request, timeout=timeout)  # a call's own timeout wins
    return session


@lru_cache(maxsize=1)
def _get_sf_client() -> Any:
    """
    Create and cache a ``simple_salesforce.Salesforce`` client.

    Uses the OAuth2 REST token endpoint (not SOAP) to authenticate,
    which works in newer Salesforce orgs where SOAP login is disabled
    by default.

    Auth priority:
    1. OAuth2 Client Credentials Flow (if SF_CLIENT_ID set)
    2. OAuth2 Username-Password Flow via REST (fallback)

    Returns
    -------
    Salesforce
        An authenticated ``simple_salesforce.Salesforce`` instance.
    """
    try:
        from simple_salesforce import Salesforce
    except ImportError as exc:
        raise ImportError(
            "simple_salesforce is required for Salesforce integration. "
            "Install it with: pip install simple-salesforce"
        ) from exc

    import requests

    from app.config import get_settings

    s = get_settings()

    if not s.salesforce_configured:
        raise ValueError(
            "Salesforce credentials are not fully configured. "
            "Set SF_CLIENT_ID, SF_CLIENT_SECRET, SF_USERNAME, and SF_PASSWORD "
            "in your environment variables."
        )

    # The OAuth2 token endpoint must be the org's My Domain: client-credentials is ONLY served
    # there (login.salesforce.com returns invalid_grant "request not supported on this domain"),
    # and username-password works there too. sf_instance_url IS the My Domain in prod, and falls
    # back to the configured default (login.salesforce.com) when unset.
    token_url = f"{s.sf_instance_url.rstrip('/')}/services/oauth2/token"

    # --- Attempt 1: OAuth2 Client Credentials Flow (server-to-server) ---
    if s.sf_client_id and s.sf_client_secret:
        try:
            resp = requests.post(token_url, data={
                "grant_type": "client_credentials",
                "client_id": s.sf_client_id.get_secret_value(),
                "client_secret": s.sf_client_secret.get_secret_value(),
            }, timeout=s.sf_request_timeout)
            if resp.status_code == 200:
                token_data = resp.json()
                sf = Salesforce(
                    instance_url=token_data["instance_url"],
                    session_id=token_data["access_token"],
                    session=_sf_session(s.sf_request_timeout),
                )
                logger.info(
                    "Salesforce client authenticated via Client Credentials Flow (instance: %s)",
                    token_data["instance_url"],
                )
                return sf
            else:
                logger.warning(
                    "Client Credentials Flow failed (%s): %s — trying username-password",
                    resp.status_code,
                    resp.text[:200],
                )
        except Exception:
            logger.warning(
                "Client Credentials Flow failed, falling back to username-password",
                exc_info=True,
            )

    # --- Attempt 2: OAuth2 Username-Password Flow via REST ---
    # sf_password is guaranteed present here: salesforce_configured (checked above)
    # requires it, so mypy's None-narrowing is a false positive.
    password = s.sf_password.get_secret_value()  # type: ignore[union-attr]
    security_token = (
        s.sf_security_token.get_secret_value()
        if s.sf_security_token
        else ""
    )

    token_payload = {
        "grant_type": "password",
        "client_id": (
            s.sf_client_id.get_secret_value() if s.sf_client_id else ""
        ),
        "client_secret": (
            s.sf_client_secret.get_secret_value() if s.sf_client_secret else ""
        ),
        "username": s.sf_username,
        "password": f"{password}{security_token}",
    }

    resp = requests.post(token_url, data=token_payload, timeout=s.sf_request_timeout)

    if resp.status_code != 200:
        error_data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"error": resp.text}
        raise RuntimeError(
            f"Salesforce OAuth2 login failed ({resp.status_code}): "
            f"{error_data.get('error', 'unknown')} — {error_data.get('error_description', resp.text[:200])}"
        )

    token_data = resp.json()
    sf = Salesforce(
        instance_url=token_data["instance_url"],
        session_id=token_data["access_token"],
        session=_sf_session(s.sf_request_timeout),
    )
    logger.info(
        "Salesforce client authenticated via OAuth2 username-password (instance: %s)",
        token_data["instance_url"],
    )
    return sf


def reset_sf_client() -> None:
    """Clear the cached Salesforce client (useful for testing or re-auth)."""
    _get_sf_client.cache_clear()
    logger.info("Salesforce client cache cleared")


# ---------------------------------------------------------------------------
# Async wrapper
# ---------------------------------------------------------------------------

async def _run_sync(func: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Run a synchronous ``simple_salesforce`` call in a thread pool so it
    doesn't block the async event loop.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: func(*args, **kwargs))


async def _sf_call_with_retry(operation: Any) -> Any:
    """
    Invoke a Salesforce operation, refreshing the cached client and retrying
    once if the session has expired.

    ``operation`` is a callable that takes a ``Salesforce`` client and returns
    the sync API result. It is invoked inside a thread pool via ``_run_sync``.
    The client is fetched via ``_get_sf_client()`` on each attempt so a retry
    picks up a freshly authenticated client after ``reset_sf_client()``.
    """
    from simple_salesforce.exceptions import SalesforceExpiredSession

    try:
        return await _run_sync(lambda: operation(_get_sf_client()))
    except SalesforceExpiredSession:
        logger.warning(
            "Salesforce session expired; clearing cached client and retrying"
        )
        reset_sf_client()
        return await _run_sync(lambda: operation(_get_sf_client()))


def _error_codes(content: Any) -> list[dict[str, Any]]:
    """Each Salesforce error's errorCode and field names, without its ``message``."""
    return [
        {"errorCode": item.get("errorCode"), "fields": item.get("fields")}
        for item in (content if isinstance(content, list) else [content])
        if isinstance(item, dict)
    ]


def salesforce_error_summary(exc: BaseException) -> str | None:
    """
    A Salesforce API error as its class, HTTP status, errorCode(s) and field
    names, or ``None`` when no ``SalesforceError`` is in *exc*'s chain.

    Log this, never the error's own text or traceback: the text quotes the
    request URL (the lead lookup's carries the email) and Salesforce's reply,
    whose ``message`` can repeat a name, a company or an email it rejected.
    The chain (``__cause__`` and ``__context__``) is searched too, since a
    traceback prints it: a re-auth that fails after an expired session raises
    with the ``SalesforceExpiredSession`` as its context. The raised class then
    comes first: ``ConnectionError after SalesforceExpiredSession status=401 ...``.

    Never raises: when the summary can't be built it returns ``None``, so the
    caller still writes its line, with the traceback as for any other failure.
    """
    try:
        from simple_salesforce.exceptions import SalesforceError

        chain = [exc]
        for current in chain:  # grows as each one's cause and context are added
            if isinstance(current, SalesforceError):
                # ``content`` is annotated bytes, but it is the reply as simple_salesforce
                # parsed it: a list of error dicts, or the body's text when it wasn't JSON.
                errors = _error_codes(current.content)
                summary = f"{type(current).__name__} status={current.status} errors={errors}"
                return summary if current is exc else f"{type(exc).__name__} after {summary}"
            for linked in (current.__cause__, current.__context__):
                # Compared by identity, so a cycle in the chain ends the walk.
                if linked is not None and not any(linked is seen for seen in chain):
                    chain.append(linked)
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Lead lookup (dedup)
# ---------------------------------------------------------------------------

async def find_lead_by_email(email: str | None) -> str | None:
    """
    Return the Id of an existing Lead with this email, or None.

    Lets the bot reuse a Lead for repeat visitors / retried turns instead of
    creating duplicates.  Most recently created Lead wins if several share the
    email.  Offloaded through the same retry wrapper as the write calls.
    """
    if not email:
        return None

    from simple_salesforce import format_soql

    soql = format_soql(
        "SELECT Id FROM Lead WHERE Email = {email} ORDER BY CreatedDate DESC LIMIT 1",
        email=email,
    )
    result = await _sf_call_with_retry(lambda sf: sf.query(soql))
    records = result.get("records", [])
    if records:
        lead_id = records[0]["Id"]
        logger.info("Found existing Lead %s by email", lead_id)
        return lead_id
    return None


# ---------------------------------------------------------------------------
# Lead creation
# ---------------------------------------------------------------------------

async def create_lead(
    lead_data: dict[str, Any],
    qualification_data: dict[str, Any],
    lead_score: int = 0,
    description: str = "",
) -> str:
    """
    Create a Lead record in Salesforce.

    Merges core contact fields, custom qualification fields, and the
    lead score into a single API payload.

    Parameters
    ----------
    lead_data : dict
        Contact info: first_name, last_name, email, company, phone, title.
    qualification_data : dict
        Qualification signals: budget_range, timeline, company_size,
        pain_points, decision_maker, current_solution.
    lead_score : int
        Computed lead quality score (0–100).
    description : str
        Transcript summary for the Lead Description field.

    Returns
    -------
    str
        The Salesforce Lead record ID (18-char).

    Raises
    ------
    SalesforceError
        If the API call fails.
    """
    # --- Build core fields ---
    payload: dict[str, Any] = {
        "LeadSource": "Web Chat",
        "Status": "New",
    }

    # Map lead_data keys to Salesforce field names
    field_map = {
        "first_name": "FirstName",
        "last_name": "LastName",
        "email": "Email",
        "company": "Company",
        "phone": "Phone",
        "title": "Title",
    }
    for key, sf_field in field_map.items():
        value = lead_data.get(key)
        if value:
            payload[sf_field] = value

    # Salesforce requires LastName and Company at minimum
    if "LastName" not in payload:
        payload["LastName"] = "Unknown"
    if "Company" not in payload:
        payload["Company"] = lead_data.get("company", "Unknown")

    # --- Add custom fields ---
    qd = qualification_data

    if qd.get("budget_range") and qd["budget_range"] != "Unknown":
        payload["Budget_Range__c"] = qd["budget_range"]

    if qd.get("timeline") and qd["timeline"] != "Unknown":
        payload["Timeline__c"] = qd["timeline"]

    if qd.get("company_size") and qd["company_size"] != "Unknown":
        payload["Company_Size__c"] = qd["company_size"]

    if qd.get("pain_points"):
        # Join pain points into a semicolon-separated string
        # (Long Text Area field, max 32000 chars)
        pain_text = "; ".join(qd["pain_points"])
        payload["Pain_Points__c"] = pain_text[:32000]

    payload["Lead_Score__c"] = lead_score

    if description:
        payload["Description"] = description[:32000]

    # --- Create the record ---
    # Field names only: the values are the visitor's contact details.
    logger.info("Creating Salesforce Lead (%d fields)", len(payload))
    logger.debug("Lead payload fields: %s", sorted(payload))

    result = await _sf_call_with_retry(lambda sf: sf.Lead.create(payload))

    if not result.get("success"):
        # errorCode and field names only: an error's message can repeat a lead value.
        errors = _error_codes(result.get("errors"))
        raise RuntimeError(f"Salesforce Lead creation failed: {errors}")

    lead_id = result["id"]
    logger.info("Salesforce Lead created successfully: %s", lead_id)
    return lead_id


# ---------------------------------------------------------------------------
# Task creation (transcript attachment)
# ---------------------------------------------------------------------------

async def create_transcript_task(
    lead_id: str,
    transcript: str,
    subject: str | None = None,
) -> str:
    """
    Create a Task record linked to a Lead containing the chat transcript.

    Parameters
    ----------
    lead_id : str
        The Salesforce Lead ID to link the Task to (WhoId).
    transcript : str
        Full conversation transcript text.
    subject : str | None
        Task subject line.  Defaults to
        ``"AI Chat Transcript - {date}"``.

    Returns
    -------
    str
        The Salesforce Task record ID (18-char).

    Raises
    ------
    SalesforceError
        If the API call fails.
    """
    if subject is None:
        subject = f"AI Chat Transcript - {date.today().isoformat()}"

    payload = {
        "WhoId": lead_id,
        "Subject": subject,
        "Description": transcript[:32000],
        "Status": "Completed",
        "Priority": "Normal",
        "ActivityDate": date.today().isoformat(),
    }

    logger.info("Creating Salesforce Task for Lead %s: %s", lead_id, subject)
    # The transcript's length only: the payload holds the whole chat.
    logger.debug("Task payload: transcript_len=%d", len(payload["Description"]))

    result = await _sf_call_with_retry(lambda sf: sf.Task.create(payload))

    if not result.get("success"):
        # errorCode and field names only: an error's message can repeat the transcript.
        errors = _error_codes(result.get("errors"))
        raise RuntimeError(f"Salesforce Task creation failed: {errors}")

    task_id = result["id"]
    logger.info("Salesforce Task created successfully: %s", task_id)

    # --- Update Lead with the transcript Task ID ---
    try:
        await _sf_call_with_retry(
            lambda sf: sf.Lead.update(
                lead_id, {"Chat_Transcript_ID__c": task_id}
            )
        )
        logger.info("Lead %s updated with Chat_Transcript_ID__c: %s", lead_id, task_id)
    except Exception as exc:
        # Non-fatal — the Task is already linked via WhoId
        summary = salesforce_error_summary(exc)
        logger.warning(
            "Failed to update Chat_Transcript_ID__c on Lead %s (non-fatal)",
            lead_id,
            exc_info=summary is None,
        )
        if summary:
            logger.warning("Salesforce error detail: %s", summary)

    return task_id


# ---------------------------------------------------------------------------
# Utility: verify Salesforce connection
# ---------------------------------------------------------------------------

async def verify_connection() -> dict[str, Any]:
    """
    Test the Salesforce connection by querying org limits.

    Returns a dict with connection status and org info.  Useful for
    health checks and startup verification.
    """
    try:
        limits = await _sf_call_with_retry(lambda sf: sf.limits())
        sf = _get_sf_client()

        daily_api = limits.get("DailyApiRequests", {})
        return {
            "connected": True,
            "instance_url": sf.sf_instance,
            "api_calls_remaining": daily_api.get("Remaining", "unknown"),
            "api_calls_max": daily_api.get("Max", "unknown"),
        }
    except Exception as exc:
        logger.error("Salesforce connection verification failed: %s", exc)
        return {
            "connected": False,
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Utility: clean up test records
# ---------------------------------------------------------------------------

async def delete_record(sobject: str, record_id: str) -> bool:
    """
    Delete a Salesforce record by type and ID.

    Intended for test cleanup only — not used in production flows.

    Parameters
    ----------
    sobject : str
        Salesforce object type (e.g. "Lead", "Task").
    record_id : str
        The 18-character record ID.

    Returns
    -------
    bool
        True if deletion succeeded.
    """
    try:
        await _sf_call_with_retry(
            lambda sf: getattr(sf, sobject).delete(record_id)
        )
        logger.info("Deleted %s record: %s", sobject, record_id)
        return True
    except Exception as exc:
        summary = salesforce_error_summary(exc)
        logger.warning("Failed to delete %s %s", sobject, record_id, exc_info=summary is None)
        if summary:
            logger.warning("Salesforce error detail: %s", summary)
        return False
