"""
Tests for MCP server tools — validates tool registration and helpers.
"""

import json

import pytest

from whatsapp_mcp.meta_api import MetaAPIError
from whatsapp_mcp.server import (
    _bucket_alignment,
    _build_template_payload,
    _clicked_total,
    _format_error,
    _normalize_components,
    _normalize_phone,
    _read_click_decay_cutoff,
    _utc_midnight_ts,
    mcp,
)


class TestHelpers:
    def test_normalize_phone_with_plus(self):
        assert _normalize_phone("+919876543210") == "919876543210"

    def test_normalize_phone_without_plus(self):
        assert _normalize_phone("919876543210") == "919876543210"

    def test_normalize_phone_with_spaces(self):
        assert _normalize_phone("+91 98765 43210") == "919876543210"

    def test_normalize_phone_with_dashes(self):
        assert _normalize_phone("+91-9876-543210") == "919876543210"

    def test_normalize_phone_with_parens(self):
        assert _normalize_phone("+1 (234) 567-8901") == "12345678901"

    def test_normalize_components_lowercase(self):
        result = _normalize_components([
            {"type": "HEADER", "format": "TEXT", "text": "Hi"},
            {"type": "BODY", "text": "Hello"},
            {"type": "FOOTER", "text": "Bye"},
            {"type": "BUTTONS", "buttons": []},
        ])
        assert [c["type"] for c in result] == ["header", "body", "footer", "buttons"]

    def test_normalize_components_already_lowercase(self):
        result = _normalize_components([{"type": "body", "text": "Hello"}])
        assert result[0]["type"] == "body"

    def test_build_template_payload(self):
        payload = _build_template_payload(
            "test", "marketing", "en",
            [{"type": "BODY", "text": "Hello"}],
        )
        assert payload["name"] == "test"
        assert payload["category"] == "MARKETING"
        assert payload["language"] == "en"
        assert payload["components"][0]["type"] == "body"
        assert "parameter_format" not in payload

    def test_build_template_payload_named_params(self):
        payload = _build_template_payload(
            "greet", "marketing", "en",
            [{"type": "BODY", "text": "Hello {{customer_name}}, your order {{order_id}} is ready."}],
        )
        assert payload["parameter_format"] == "NAMED"

    def test_build_template_payload_positional_params(self):
        payload = _build_template_payload(
            "greet", "marketing", "en",
            [{"type": "BODY", "text": "Hello {{1}}, your order {{2}} is ready."}],
        )
        assert "parameter_format" not in payload


class TestToolRegistration:
    def test_all_tools_registered(self):
        tools = list(mcp._tool_manager._tools.keys())
        expected = [
            "validate_template",
            "create_template",
            "list_templates",
            "get_template_detail",
            "check_template_status",
            "get_template_analytics",
            "delete_template",
            "send_template_message",
            "send_bulk_template_messages",
        ]
        assert sorted(tools) == sorted(expected)

    def test_tool_count(self):
        assert len(mcp._tool_manager._tools) == 9


class TestAnalyticsHelpers:
    """The bucket-timezone and click-count helpers behind get_template_analytics."""

    def test_utc_midnight_ts(self):
        # 2026-09-16T00:00:00Z
        assert _utc_midnight_ts("2026-09-16") == 1789516800

    def test_alignment_detects_utc(self):
        starts = [_utc_midnight_ts("2026-09-15"), _utc_midnight_ts("2026-09-16")]
        result = _bucket_alignment(starts)
        assert result["determinable"] is True
        assert result["is_utc"] is True
        assert result["utc_offset_seconds"] == 0
        assert result["bucket_timezone"] == "UTC+00:00"

    def test_alignment_detects_positive_offset(self):
        """A UTC+4 WABA opens its day at 20:00 UTC the previous calendar day."""
        starts = [_utc_midnight_ts("2026-09-16") - 4 * 3600]
        result = _bucket_alignment(starts)
        assert result["is_utc"] is False
        assert result["utc_offset_seconds"] == 14400
        assert result["bucket_timezone"] == "UTC+04:00"

    def test_alignment_detects_negative_offset(self):
        """A UTC-5 WABA must not be reported as UTC+19."""
        starts = [_utc_midnight_ts("2026-09-16") + 5 * 3600]
        result = _bucket_alignment(starts)
        assert result["utc_offset_seconds"] == -18000
        assert result["bucket_timezone"] == "UTC-05:00"

    def test_alignment_detects_half_hour_offset(self):
        starts = [_utc_midnight_ts("2026-09-16") - 5 * 3600 - 1800]
        result = _bucket_alignment(starts)
        assert result["utc_offset_seconds"] == 19800
        assert result["bucket_timezone"] == "UTC+05:30"

    def test_alignment_undeterminable_when_empty(self):
        result = _bucket_alignment([])
        assert result["determinable"] is False

    def test_alignment_undeterminable_when_inconsistent(self):
        starts = [
            _utc_midnight_ts("2026-09-16"),
            _utc_midnight_ts("2026-09-16") - 4 * 3600,
        ]
        result = _bucket_alignment(starts)
        assert result["determinable"] is False
        assert result["observed_offsets_seconds"] == [0, 72000]

    def test_clicked_total_sums_button_breakdown(self):
        point = {"clicked": [{"count": 3}, {"count": 4}]}
        assert _clicked_total(point) == 7

    def test_clicked_total_absent_stays_none(self):
        """Not measured must not collapse to a measured zero."""
        assert _clicked_total({"sent": 5}) is None

    def test_clicked_total_empty_list_is_zero(self):
        assert _clicked_total({"clicked": []}) == 0

    def test_clicked_total_accepts_scalar(self):
        assert _clicked_total({"clicked": 9}) == 9


class TestErrorFormatting:
    """Meta hides the real cause outside `message`; _format_error must surface it."""

    def test_prefers_error_user_msg_over_generic_message(self):
        """Regression: subcode 4182004 read as 'An unknown error occurred'."""
        e = MetaAPIError(
            message="An unknown error occurred",
            code=1,
            raw={
                "error": {
                    "message": "An unknown error occurred",
                    "code": 1,
                    "error_subcode": 4182004,
                    "error_user_msg": (
                        "Template Insights have not been enabled for this "
                        "WhatsApp Business Account."
                    ),
                }
            },
        )
        out = _format_error(e)
        assert "Template Insights have not been enabled" in out
        assert "[Meta Error 1/4182004]" in out
        assert "An unknown error occurred" not in out

    def test_falls_back_to_error_data(self):
        e = MetaAPIError(
            message="An unknown error occurred",
            code=1,
            raw={"error": {"code": 1, "error_data": "the specific reason"}},
        )
        assert "the specific reason" in _format_error(e)

    def test_falls_back_to_message_when_no_detail(self):
        e = MetaAPIError(message="Rate limit hit", code=130, raw={"error": {"code": 130}})
        out = _format_error(e)
        assert out == "[Meta Error 130] Rate limit hit"

    def test_handles_missing_raw(self):
        e = MetaAPIError(message="boom", code=None, raw=None)
        assert _format_error(e) == "boom"

    def test_non_meta_exception_passthrough(self):
        assert _format_error(ValueError("plain")) == "plain"


class TestReadClickDecay:
    """Meta zeroes read/click counters after 7 days; the cutoff must be exact."""

    def test_cutoff_is_seven_days_before_today_utc_midnight(self):
        now = _utc_midnight_ts("2026-09-17") + 12 * 3600  # midday
        cutoff = _read_click_decay_cutoff(now)
        assert cutoff == _utc_midnight_ts("2026-09-10")

    def test_cutoff_is_midnight_aligned(self):
        now = _utc_midnight_ts("2026-09-17") + 23 * 3600 + 3599
        assert _read_click_decay_cutoff(now) % 86400 == 0

    def test_yesterday_is_inside_the_live_window(self):
        now = _utc_midnight_ts("2026-09-17") + 7 * 3600
        assert _utc_midnight_ts("2026-09-16") >= _read_click_decay_cutoff(now)

    def test_backfill_start_is_outside_the_live_window(self):
        """The requested 2026-09-16 backfill start is fine; older is not."""
        now = _utc_midnight_ts("2026-09-17") + 7 * 3600
        cutoff = _read_click_decay_cutoff(now)
        assert _utc_midnight_ts("2026-09-01") < cutoff
