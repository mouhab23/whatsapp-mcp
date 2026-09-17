"""
WhatsApp MCP Server

Exposes WhatsApp Business API template management and messaging
as MCP tools for Claude, Cursor, VS Code Copilot, and other MCP clients.
"""

import contextvars
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP

from whatsapp_mcp.config import get_config, validate_config
from whatsapp_mcp.meta_api import MetaAPI, MetaAPIError

logger = logging.getLogger(__name__)

mcp = FastMCP(
    "WhatsApp MCP",
    instructions=(
        "Manage WhatsApp Business templates and send template messages "
        "via Meta Cloud API."
    ),
)

# ── Per-request credentials (for streamable-http mode) ───────────────

_request_credentials: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "_request_credentials", default=None
)

# ── Shared API client (for stdio mode) ───────────────────────────────

_api: MetaAPI | None = None


def _get_api() -> MetaAPI:
    """Get or create a MetaAPI client.

    In HTTP mode: reads credentials from per-request headers (via context var).
    In stdio mode: reads credentials from env vars (cached singleton).
    """
    # Check for per-request credentials from HTTP headers
    creds = _request_credentials.get()
    if creds:
        return MetaAPI(
            access_token=creds["access_token"],
            waba_id=creds["waba_id"],
            phone_number_id=creds["phone_number_id"],
            app_id=creds.get("app_id", ""),
            api_version=creds.get("api_version", "v24.0"),
        )

    # Fall back to env vars (stdio mode)
    global _api
    if _api is None:
        config = get_config()
        validate_config(config)
        _api = MetaAPI(
            access_token=config["access_token"],
            waba_id=config["waba_id"],
            phone_number_id=config["phone_number_id"],
            app_id=config["app_id"],
            api_version=config["api_version"],
        )
    return _api


def _format_error(e: Exception) -> str:
    """Format an exception for user-friendly display."""
    if isinstance(e, MetaAPIError):
        err = (e.raw or {}).get("error", {})
        if not isinstance(err, dict):
            err = {}

        # Meta routinely puts "An unknown error occurred" in `message` and the
        # actual, actionable cause in `error_user_msg`/`error_data` — e.g. a
        # disabled Template Insights flag arrives as subcode 4182004 with the
        # real reason only in those fields. Preferring `message` turned an
        # account-config problem into an unexplained failure, so the specific
        # field wins and the subcode is kept for lookups.
        specific = err.get("error_user_msg") or err.get("error_data")
        if isinstance(specific, dict):
            specific = specific.get("details") or json.dumps(specific)
        msg = specific or str(e)

        if e.code:
            subcode = err.get("error_subcode")
            tag = f"[Meta Error {e.code}/{subcode}]" if subcode else f"[Meta Error {e.code}]"
            msg = f"{tag} {msg}"
        return msg
    return str(e)


# ── Helper: build Meta payload from user-friendly input ──────────────


def _normalize_components(components: list[dict]) -> list[dict]:
    """Normalize component type fields to lowercase (Meta API format)."""
    normalized = []
    for comp in components:
        c = dict(comp)
        if "type" in c:
            c["type"] = c["type"].lower()
        normalized.append(c)
    return normalized


def _build_template_payload(
    name: str,
    category: str,
    language: str,
    components: list[dict],
) -> dict:
    """Build the Meta API payload for template creation."""
    normalized = _normalize_components(components)
    payload: dict[str, Any] = {
        "name": name,
        "category": category.upper(),
        "language": language,
        "components": normalized,
    }
    # Detect named placeholders like {{customer_name}} in body text
    for comp in normalized:
        if comp.get("type") == "body" and comp.get("text"):
            if re.search(r"\{\{[a-zA-Z_]\w*\}\}", comp["text"]):
                payload["parameter_format"] = "NAMED"
                break
    return payload


def _utc_midnight_ts(date_str: str) -> int:
    """Parse a YYYY-MM-DD string into the Unix timestamp of its UTC midnight."""
    d = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def _bucket_alignment(bucket_starts: list[int]) -> dict:
    """
    Derive the timezone the analytics buckets are aligned to.

    Meta does not label the timezone in the template_analytics response, so it
    is read back off the bucket boundaries themselves: a bucket that opens at
    UTC midnight has a start divisible by 86400. Anything else is a local
    midnight, and the remainder gives the offset. This is measured rather than
    assumed because a non-UTC WABA shifts every count across midnight relative
    to a UTC-day report.
    """
    if not bucket_starts:
        return {"determinable": False, "reason": "no data points returned"}

    remainders = {ts % 86400 for ts in bucket_starts}
    if len(remainders) > 1:
        return {
            "determinable": False,
            "reason": "data points are not on a consistent day boundary",
            "observed_offsets_seconds": sorted(remainders),
        }

    rem = remainders.pop()
    offset_seconds = (86400 - rem) % 86400
    # Normalize into the real UTC offset range (-12:00 .. +14:00).
    if offset_seconds > 14 * 3600:
        offset_seconds -= 86400

    sign = "+" if offset_seconds >= 0 else "-"
    mag = abs(offset_seconds)
    label = f"UTC{sign}{mag // 3600:02d}:{(mag % 3600) // 60:02d}"

    return {
        "determinable": True,
        "is_utc": offset_seconds == 0,
        "utc_offset_seconds": offset_seconds,
        "bucket_timezone": label,
    }


def _read_click_decay_cutoff(now_ts: int) -> int:
    """
    Unix timestamp of the oldest UTC day whose read/click counts are still live.

    Meta retains read and click events for only 7 days after a message is
    sent, and past that it resets those counters to zero rather than dropping
    them. A backfill reaching further back therefore returns real-looking
    zeroes, so callers are warned rather than left to load them.
    """
    today_midnight = (now_ts // 86400) * 86400
    return today_midnight - 7 * 86400


def _clicked_total(point: dict) -> int | None:
    """
    Sum a data point's click counts.

    Meta returns `clicked` as a list of per-button objects, not a scalar, and
    omits the key entirely when the metric was not requested or the template
    has no trackable buttons. That omission stays None rather than becoming 0,
    so a caller cannot mistake "not measured" for "measured zero".
    """
    clicks = point.get("clicked")
    if clicks is None:
        return None
    if isinstance(clicks, (int, float)):
        return int(clicks)
    if isinstance(clicks, list):
        return sum(int(c.get("count", 0)) for c in clicks)
    return None


def _normalize_phone(phone: str) -> str:
    """Normalize a phone number: strip spaces/dashes/+, digits only."""
    cleaned = re.sub(r"[\s\-\(\)+]", "", phone)
    return cleaned


# ═════════════════════════════════════════════════════════════════════
# TEMPLATE TOOLS (7)
# ═════════════════════════════════════════════════════════════════════


@mcp.tool()
async def validate_template(
    name: str,
    category: str,
    language: str,
    components: list[dict],
    template_type: str = "TEXT",
    is_lto: bool = False,
) -> str:
    """
    Validate a WhatsApp template against Meta's rules before submitting.

    Use this to check for errors before creating a template.

    Args:
        name: Template name (lowercase, underscores, starts with letter)
        category: MARKETING or UTILITY
        language: Language code (e.g. "en", "en_US", "hi")
        components: List of component dicts (HEADER, BODY, FOOTER, BUTTONS)
        template_type: TEXT, IMAGE, VIDEO, DOCUMENT, CAROUSEL, CATALOG, etc.
        is_lto: True if this is a Limited Time Offer template

    Returns:
        Validation result with any errors found.
    """
    errors = []

    # Basic name validation
    if not name:
        errors.append({"field": "name", "message": "Template name is required"})
    elif not re.match(r"^[a-z][a-z0-9_]*$", name):
        errors.append({
            "field": "name",
            "message": "Name must start with a letter, use only lowercase letters, numbers, and underscores",
        })
    elif len(name) > 512:
        errors.append({"field": "name", "message": "Name must be 512 characters or less"})

    if category.upper() not in ("MARKETING", "UTILITY"):
        errors.append({"field": "category", "message": "Category must be MARKETING or UTILITY"})

    if not components:
        errors.append({"field": "components", "message": "At least one component is required"})

    # Run Pydantic validator
    if not errors:
        payload = _build_template_payload(name, category, language, components)
        buttons = None
        for comp in components:
            if comp.get("type", "").upper() == "BUTTONS":
                buttons = comp.get("buttons", [])
                break

        api = _get_api()
        pydantic_errors = api.validate_create_payload(
            payload, category, template_type, is_lto, buttons
        )
        errors.extend(pydantic_errors)

    if errors:
        return json.dumps({
            "valid": False,
            "error_count": len(errors),
            "errors": errors,
        }, indent=2)

    return json.dumps({
        "valid": True,
        "message": "Template is valid and ready to submit.",
    }, indent=2)


@mcp.tool()
async def create_template(
    name: str,
    category: str,
    language: str,
    components: list[dict],
) -> str:
    """
    Create and submit a WhatsApp template to Meta for approval.

    The template will go through Meta's review process. Check status
    with check_template_status after submission.

    Args:
        name: Template name (lowercase, underscores, starts with letter, max 512)
        category: MARKETING or UTILITY
        language: Language code (e.g. "en", "en_US", "hi")
        components: List of component dicts. Each has a "type" (HEADER, BODY,
            FOOTER, BUTTONS) and type-specific fields. Example:
            [
                {"type": "HEADER", "format": "TEXT", "text": "Hello {{1}}",
                 "example": {"header_text": ["John"]}},
                {"type": "BODY", "text": "Your order {{1}} is {{2}}.",
                 "example": {"body_text": [["ORD-123", "confirmed"]]}},
                {"type": "FOOTER", "text": "Reply STOP to opt out"},
                {"type": "BUTTONS", "buttons": [
                    {"type": "QUICK_REPLY", "text": "Track Order"},
                    {"type": "URL", "text": "View Details",
                     "url": "https://example.com/order/{{1}}",
                     "example": ["https://example.com/order/123"]}
                ]}
            ]

    Returns:
        JSON with template ID and status on success, or error details.
    """
    try:
        api = _get_api()
        payload = _build_template_payload(name, category, language, components)
        result = await api.submit_template(payload)
        return json.dumps({
            "success": True,
            "template_id": result.get("id"),
            "status": result.get("status", "PENDING"),
            "message": f"Template '{name}' submitted for review.",
        }, indent=2)
    except MetaAPIError as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)


@mcp.tool()
async def list_templates(
    limit: int = 20,
    after: str | None = None,
    name: str | None = None,
    status: str | None = None,
    category: str | None = None,
) -> str:
    """
    List WhatsApp message templates.

    Args:
        limit: Max templates to return (1-100, default 20)
        after: Pagination cursor for next page
        name: Filter by template name (exact match)
        status: Filter by status: APPROVED, PENDING, REJECTED, PAUSED, DISABLED
        category: Filter by category: MARKETING, UTILITY

    Returns:
        JSON with list of templates and pagination info.
    """
    try:
        api = _get_api()
        result = await api.list_templates(
            limit=min(max(limit, 1), 100),
            after=after,
            name=name,
            status=status,
            category=category,
        )

        templates = result.get("data", [])
        paging = result.get("paging", {})

        # Summarize for readability
        summary = []
        for t in templates:
            summary.append({
                "id": t.get("id"),
                "name": t.get("name"),
                "status": t.get("status"),
                "category": t.get("category"),
                "language": t.get("language"),
                "quality_score": t.get("quality_score"),
            })

        response: dict[str, Any] = {
            "count": len(summary),
            "templates": summary,
        }
        if paging.get("cursors", {}).get("after"):
            response["next_cursor"] = paging["cursors"]["after"]
            response["has_more"] = True

        return json.dumps(response, indent=2)

    except MetaAPIError as e:
        return json.dumps({"error": _format_error(e)}, indent=2)
    except Exception as e:
        return json.dumps({"error": _format_error(e)}, indent=2)


@mcp.tool()
async def get_template_detail(
    template_name: str | None = None,
    template_id: str | None = None,
) -> str:
    """
    Get full details of a WhatsApp template by name or ID.

    Provide either template_name or template_id (not both).

    Args:
        template_name: Template name to look up
        template_id: Meta template ID to look up directly

    Returns:
        JSON with full template details including components.
    """
    try:
        api = _get_api()

        if template_id:
            result = await api.get_template(template_id)
            return json.dumps(result, indent=2)

        if template_name:
            result = await api.list_templates(limit=100, name=template_name)
            templates = result.get("data", [])
            if not templates:
                return json.dumps({
                    "error": f"No template found with name '{template_name}'",
                }, indent=2)
            # Return all language variants
            if len(templates) == 1:
                return json.dumps(templates[0], indent=2)
            return json.dumps({
                "name": template_name,
                "variants": len(templates),
                "templates": templates,
            }, indent=2)

        return json.dumps({
            "error": "Provide either template_name or template_id.",
        }, indent=2)

    except MetaAPIError as e:
        return json.dumps({"error": _format_error(e)}, indent=2)
    except Exception as e:
        return json.dumps({"error": _format_error(e)}, indent=2)


@mcp.tool()
async def check_template_status(
    template_name: str | None = None,
    template_id: str | None = None,
) -> str:
    """
    Check the approval status of a WhatsApp template.

    Use this after creating a template to see if Meta approved or rejected it.

    Args:
        template_name: Template name to check
        template_id: Meta template ID to check directly

    Returns:
        JSON with current status (APPROVED, PENDING, REJECTED, etc.)
    """
    try:
        api = _get_api()

        if template_id:
            result = await api.get_template(template_id)
            return json.dumps({
                "name": result.get("name"),
                "status": result.get("status"),
                "quality_score": result.get("quality_score"),
                "rejected_reason": result.get("rejected_reason"),
            }, indent=2)

        if template_name:
            result = await api.list_templates(limit=100, name=template_name)
            templates = result.get("data", [])
            if not templates:
                return json.dumps({
                    "error": f"No template found with name '{template_name}'",
                }, indent=2)

            statuses = []
            for t in templates:
                statuses.append({
                    "id": t.get("id"),
                    "language": t.get("language"),
                    "status": t.get("status"),
                    "quality_score": t.get("quality_score"),
                    "rejected_reason": t.get("rejected_reason"),
                })

            if len(statuses) == 1:
                return json.dumps(statuses[0], indent=2)

            return json.dumps({
                "name": template_name,
                "statuses": statuses,
            }, indent=2)

        return json.dumps({
            "error": "Provide either template_name or template_id.",
        }, indent=2)

    except MetaAPIError as e:
        return json.dumps({"error": _format_error(e)}, indent=2)
    except Exception as e:
        return json.dumps({"error": _format_error(e)}, indent=2)


@mcp.tool()
async def get_template_analytics(
    template_ids: list[str] | str,
    start_date: str,
    end_date: str,
    granularity: str = "DAILY",
    metric_types: list[str] | None = None,
    use_waba_timezone: bool = False,
) -> str:
    """
    Get delivery metrics (sent, delivered, read, clicked) for templates.

    Requires Template Insights to be enabled on the WABA. When it is off,
    Meta rejects the call with subcode 4182004; check the WABA's
    `is_enabled_for_insights` field. Enabling is irreversible.

    Both dates are inclusive. Buckets are UTC days unless
    `use_waba_timezone=True`, which switches them to the account's local
    timezone — leave it off to report UTC days. The response reports the
    timezone three ways: Meta's own `waba_timezone`, the WABA's configured
    `timezone_id`, and a `bucket_alignment` block measured off the returned
    bucket boundaries, so a silent shift across midnight is visible rather
    than assumed.

    Meta's lookback is 90 days. Read and click counts survive only 7 days
    from send and then reset to zero, so any older day is flagged in
    `read_click_reliability` — those zeroes are not trustworthy.

    Args:
        template_ids: One Meta template ID, or a list of them (max 10)
        start_date: First day to include, "YYYY-MM-DD"
        end_date: Last day to include, "YYYY-MM-DD"
        granularity: DAILY (default) or HOURLY
        metric_types: Defaults to SENT, DELIVERED, READ, CLICKED
        use_waba_timezone: Bucket by the account's timezone instead of UTC

    Returns:
        JSON with per-bucket rows, the bucket timezone from every available
        source, and a read/click reliability warning where it applies.
    """
    try:
        ids = [template_ids] if isinstance(template_ids, str) else list(template_ids)
        if not ids:
            return json.dumps({"error": "Provide at least one template_id."}, indent=2)

        try:
            start_ts = _utc_midnight_ts(start_date)
            # Meta treats `end` as exclusive, so push to the following midnight
            # to keep end_date itself in the window.
            end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            ) + timedelta(days=1)
            end_ts = int(end_dt.timestamp())
        except ValueError as e:
            return json.dumps(
                {"error": f"Dates must be YYYY-MM-DD: {e}"}, indent=2
            )

        if end_ts <= start_ts:
            return json.dumps(
                {"error": "end_date must not precede start_date."}, indent=2
            )

        api = _get_api()
        # In WABA-timezone mode Meta requires date strings, not timestamps.
        result = await api.get_template_analytics(
            template_ids=ids,
            start=start_date if use_waba_timezone else start_ts,
            end=end_date if use_waba_timezone else end_ts,
            granularity=granularity,
            metric_types=metric_types,
            use_waba_timezone=use_waba_timezone,
        )

        # Flatten data_points across the response's product_type groupings.
        rows = []
        bucket_starts = []
        reported_timezones = set()
        for group in result.get("data", []):
            if group.get("waba_timezone"):
                reported_timezones.add(group["waba_timezone"])
            for point in group.get("data_points", []):
                bucket_start = point.get("start")
                if bucket_start is not None:
                    bucket_starts.append(int(bucket_start))
                rows.append(
                    {
                        "template_id": point.get("template_id"),
                        "bucket_start_unix": bucket_start,
                        "bucket_start_utc": (
                            datetime.fromtimestamp(
                                int(bucket_start), tz=timezone.utc
                            ).isoformat().replace("+00:00", "Z")
                            if bucket_start is not None
                            else None
                        ),
                        "bucket_end_unix": point.get("end"),
                        "sent": point.get("sent"),
                        "delivered": point.get("delivered"),
                        "read": point.get("read"),
                        "clicked_total": _clicked_total(point),
                        "clicked_breakdown": point.get("clicked"),
                        "product_type": group.get("product_type"),
                    }
                )

        rows.sort(key=lambda r: (r["bucket_start_unix"] or 0, r["template_id"] or ""))

        # The WABA's configured timezone is reported alongside the measured
        # alignment; a mismatch between the two is worth surfacing rather than
        # silently trusting either.
        waba_timezone_id = None
        waba_lookup_error = None
        try:
            waba = await api.get_waba_info()
            waba_timezone_id = waba.get("timezone_id")
        except Exception as e:
            waba_lookup_error = _format_error(e)

        payload = {
            "template_ids": ids,
            "granularity": granularity.upper(),
            "requested_window_utc": {
                "start_date": start_date,
                "end_date": end_date,
                "start_unix": start_ts,
                "end_unix_exclusive": end_ts,
            },
            "bucket_alignment": _bucket_alignment(bucket_starts),
            "bucketed_by": "WABA_TIMEZONE" if use_waba_timezone else "UTC",
            "waba_timezone_reported_by_meta": (
                sorted(reported_timezones) if reported_timezones else None
            ),
            "waba_timezone_id": waba_timezone_id,
            "bucket_count": len(rows),
            "data_points": rows,
        }

        # Read/click counters older than 7 days have reset to zero upstream.
        cutoff = _read_click_decay_cutoff(int(datetime.now(tz=timezone.utc).timestamp()))
        decayed = [
            r["bucket_start_utc"]
            for r in rows
            if (r["bucket_start_unix"] or 0) < cutoff
        ]
        if decayed or start_ts < cutoff:
            payload["read_click_reliability"] = {
                "warning": (
                    "Meta retains read and click events for 7 days after send, "
                    "then resets those counters to zero. `read` and "
                    "`clicked_total` for the days listed are not trustworthy "
                    "and must not be loaded as real zeroes."
                ),
                "cutoff_utc": datetime.fromtimestamp(cutoff, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                "affected_buckets": decayed,
                "sent_delivered_unaffected": True,
            }
        if waba_lookup_error:
            payload["waba_timezone_lookup_error"] = waba_lookup_error
        if not rows:
            payload["note"] = (
                "Meta returned no data points for this window. This is not the "
                "same as zeros — days with no activity are omitted entirely."
            )

        return json.dumps(payload, indent=2)

    except MetaAPIError as e:
        return json.dumps({"error": _format_error(e)}, indent=2)
    except Exception as e:
        return json.dumps({"error": _format_error(e)}, indent=2)


@mcp.tool()
async def delete_template(template_name: str) -> str:
    """
    Delete a WhatsApp template by name.

    WARNING: This permanently deletes ALL language variants of the template.

    Args:
        template_name: Name of the template to delete

    Returns:
        JSON confirming deletion.
    """
    try:
        api = _get_api()
        result = await api.delete_template(template_name)
        return json.dumps({
            "success": True,
            "message": f"Template '{template_name}' deleted.",
            "response": result,
        }, indent=2)
    except MetaAPIError as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)


# ═════════════════════════════════════════════════════════════════════
# SENDING TOOLS (2)
# ═════════════════════════════════════════════════════════════════════


@mcp.tool()
async def send_template_message(
    to: str,
    template_name: str,
    language: str = "en",
    components: list[dict] | None = None,
) -> str:
    """
    Send an approved template message to a phone number.

    Args:
        to: Recipient phone number with country code (e.g. "+919876543210")
        template_name: Name of the approved template to send
        language: Language code matching the template (default "en")
        components: Optional list of component parameter dicts for dynamic
            values. Example for a template with header image and body params:
            [
                {"type": "header", "parameters": [
                    {"type": "image", "image": {"link": "https://example.com/img.jpg"}}
                ]},
                {"type": "body", "parameters": [
                    {"type": "text", "text": "John"},
                    {"type": "text", "text": "ORD-123"}
                ]}
            ]

    Returns:
        JSON with message ID on success.
    """
    try:
        api = _get_api()
        phone = _normalize_phone(to)

        payload = {
            "messaging_product": "whatsapp",
            "to": phone,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": language},
            },
        }
        if components:
            payload["template"]["components"] = components

        result = await api.send_message(payload)

        msg_id = None
        messages = result.get("messages", [])
        if messages:
            msg_id = messages[0].get("id")

        return json.dumps({
            "success": True,
            "message_id": msg_id,
            "to": phone,
            "template": template_name,
        }, indent=2)

    except MetaAPIError as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": _format_error(e),
        }, indent=2)


@mcp.tool()
async def send_bulk_template_messages(
    to_list: list[str],
    template_name: str,
    language: str = "en",
    components: list[dict] | None = None,
) -> str:
    """
    Send an approved template message to multiple phone numbers.

    Messages are sent sequentially (one API call per recipient).
    Each result is tracked individually.

    Args:
        to_list: List of phone numbers with country code
        template_name: Name of the approved template
        language: Language code (default "en")
        components: Optional parameter components (same for all recipients)

    Returns:
        JSON with per-recipient results (successes and failures).
    """
    api = _get_api()
    results = []
    success_count = 0
    fail_count = 0

    for phone_raw in to_list:
        phone = _normalize_phone(phone_raw)
        try:
            payload = {
                "messaging_product": "whatsapp",
                "to": phone,
                "type": "template",
                "template": {
                    "name": template_name,
                    "language": {"code": language},
                },
            }
            if components:
                payload["template"]["components"] = components

            result = await api.send_message(payload)
            msg_id = None
            messages = result.get("messages", [])
            if messages:
                msg_id = messages[0].get("id")

            results.append({
                "to": phone,
                "success": True,
                "message_id": msg_id,
            })
            success_count += 1

        except MetaAPIError as e:
            results.append({
                "to": phone,
                "success": False,
                "error": _format_error(e),
            })
            fail_count += 1
        except Exception as e:
            results.append({
                "to": phone,
                "success": False,
                "error": str(e),
            })
            fail_count += 1

    return json.dumps({
        "total": len(to_list),
        "sent": success_count,
        "failed": fail_count,
        "results": results,
    }, indent=2)
