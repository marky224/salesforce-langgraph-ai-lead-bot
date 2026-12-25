"""
Tests for tools: qualification scoring and Salesforce integration.

Qualification tests run without mocks (pure deterministic logic).
Salesforce tests mock the simple_salesforce client.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.tools.qualification import (
    assess_qualification_completeness,
    compute_lead_score,
    generate_qualification_summary,
)

# ---------------------------------------------------------------------------
# Qualification scoring tests
# ---------------------------------------------------------------------------

class TestComputeLeadScore:
    """Tests for the deterministic scoring engine."""

    def test_perfect_score(self):
        result = compute_lead_score(
            qualification_data={
                "budget_range": "$100K+",
                "timeline": "Immediate",
                "company_size": "1000+",
                "decision_maker": True,
                "pain_points": ["a", "b", "c"],
            },
            lead_data={
                "first_name": "Sarah",
                "last_name": "Chen",
                "email": "s@acme.com",
                "company": "Acme",
                "phone": "555-0100",
            },
        )
        assert result["score"] == 100
        assert result["priority"] == "High"

    def test_minimum_score(self):
        result = compute_lead_score(
            qualification_data={
                "budget_range": "Unknown",
                "timeline": "Unknown",
                "company_size": "Unknown",
                "decision_maker": None,
                "pain_points": [],
            },
            lead_data={},
        )
        assert result["score"] == 0
        assert result["priority"] == "Low"

    def test_medium_priority(self):
        """A mid-tier mix should land in the Medium priority band (40-69)."""
        result = compute_lead_score(
            qualification_data={
                "budget_range": "$10K-$50K",  # 18
                "timeline": "Immediate",       # 20
                "company_size": "Unknown",
                "decision_maker": False,       # 5
                "pain_points": [],
            },
            lead_data={},
        )
        assert result["score"] == 43
        assert result["priority"] == "Medium"

    def test_high_priority_boundary(self):
        """Score of exactly 70 should be High."""
        result = compute_lead_score(
            qualification_data={
                "budget_range": "$100K+",      # 25
                "timeline": "Immediate",       # 20
                "company_size": "1000+",       # 15
                "decision_maker": None,        # 0
                "pain_points": ["one", "two"], # 10
            },
            lead_data={},
        )
        assert result["score"] == 70
        assert result["priority"] == "High"

    def test_each_budget_tier(self):
        for budget, expected in [
            ("Under $10K", 10),
            ("$10K-$50K", 18),
            ("$50K-$100K", 25),
            ("$100K+", 25),
            ("Unknown", 0),
        ]:
            result = compute_lead_score(
                {"budget_range": budget, "timeline": "Unknown",
                 "company_size": "Unknown", "decision_maker": None,
                 "pain_points": []},
                {},
            )
            assert result["breakdown"]["budget"] == expected, \
                f"Budget '{budget}' should score {expected}"

    def test_each_timeline_tier(self):
        for timeline, expected in [
            ("Immediate", 20),
            ("1-3 months", 18),
            ("3-6 months", 14),
            ("6+ months", 8),
            ("Just exploring", 3),
            ("Unknown", 0),
        ]:
            result = compute_lead_score(
                {"budget_range": "Unknown", "timeline": timeline,
                 "company_size": "Unknown", "decision_maker": None,
                 "pain_points": []},
                {},
            )
            assert result["breakdown"]["timeline"] == expected

    def test_contact_completeness_tiers(self):
        # email + name + company + phone = 10
        r1 = compute_lead_score(
            {"budget_range": "Unknown", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": []},
            {"email": "a@b.com", "first_name": "A", "company": "B", "phone": "555"},
        )
        assert r1["breakdown"]["contact_completeness"] == 10

        # email + name + company = 7
        r2 = compute_lead_score(
            {"budget_range": "Unknown", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": []},
            {"email": "a@b.com", "first_name": "A", "company": "B"},
        )
        assert r2["breakdown"]["contact_completeness"] == 7

        # email only = 2
        r3 = compute_lead_score(
            {"budget_range": "Unknown", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": []},
            {"email": "a@b.com"},
        )
        assert r3["breakdown"]["contact_completeness"] == 2

    def test_pain_point_scaling(self):
        for count, expected in [(0, 0), (1, 5), (2, 10), (3, 15), (5, 15)]:
            points = [f"point_{i}" for i in range(count)]
            result = compute_lead_score(
                {"budget_range": "Unknown", "timeline": "Unknown",
                 "company_size": "Unknown", "decision_maker": None,
                 "pain_points": points},
                {},
            )
            assert result["breakdown"]["pain_points"] == expected

    def test_rationale_contains_details(self):
        result = compute_lead_score(
            {"budget_range": "$50K-$100K", "timeline": "1-3 months",
             "company_size": "Unknown", "decision_maker": True,
             "pain_points": ["slow CRM"]},
            {"email": "a@b.com", "last_name": "Chen", "company": "Acme"},
        )
        assert "budget" in result["rationale"].lower()
        assert "timeline" in result["rationale"].lower()
        assert "decision maker" in result["rationale"].lower()


# ---------------------------------------------------------------------------
# Qualification completeness tests
# ---------------------------------------------------------------------------

class TestAssessQualificationCompleteness:
    """Tests for assess_qualification_completeness."""

    def test_fully_complete(self):
        result = assess_qualification_completeness(
            {"budget_range": "$10K-$50K", "timeline": "Immediate",
             "company_size": "51-200", "decision_maker": True,
             "pain_points": ["x"], "current_solution": "Excel"},
            {"first_name": "A", "email": "a@b.com", "company": "B", "phone": "555"},
        )
        assert result["ready"] is True
        assert result["completeness_pct"] == 100
        assert len(result["missing_fields"]) == 0

    def test_not_ready_without_email(self):
        result = assess_qualification_completeness(
            {"budget_range": "$10K-$50K", "timeline": "Immediate",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": ["x"], "current_solution": None},
            {"first_name": "A"},
        )
        assert result["ready"] is False

    def test_not_ready_with_insufficient_qual_fields(self):
        """Need at least 2 qualification fields to be ready."""
        result = assess_qualification_completeness(
            {"budget_range": "$10K-$50K", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": [], "current_solution": None},
            {"first_name": "A", "email": "a@b.com", "company": "B"},
        )
        assert result["ready"] is False
        assert result["qual_fields_captured"] == 1

    def test_ready_with_minimum_viable(self):
        """name + email + company + 2 qual fields = ready."""
        result = assess_qualification_completeness(
            {"budget_range": "$10K-$50K", "timeline": "1-3 months",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": [], "current_solution": None},
            {"last_name": "Chen", "email": "a@b.com", "company": "Acme"},
        )
        assert result["ready"] is True
        assert result["qual_fields_captured"] == 2


# ---------------------------------------------------------------------------
# Summary generation tests
# ---------------------------------------------------------------------------

class TestGenerateQualificationSummary:
    """Tests for generate_qualification_summary."""

    def test_includes_name_and_company(self):
        summary = generate_qualification_summary(
            {"budget_range": "Unknown", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": [], "current_solution": None, "goals": []},
            {"first_name": "Sarah", "last_name": "Chen", "company": "Acme"},
        )
        assert "Sarah Chen" in summary
        assert "Acme" in summary

    def test_includes_pain_points(self):
        summary = generate_qualification_summary(
            {"budget_range": "Unknown", "timeline": "Unknown",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": ["slow CRM", "manual reporting"],
             "current_solution": None, "goals": []},
            {"last_name": "Test"},
        )
        assert "slow CRM" in summary
        assert "manual reporting" in summary

    def test_includes_score(self):
        summary = generate_qualification_summary(
            {"budget_range": "$50K-$100K", "timeline": "1-3 months",
             "company_size": "Unknown", "decision_maker": None,
             "pain_points": ["x"], "current_solution": None, "goals": []},
            {"email": "a@b.com", "last_name": "Test", "company": "TestCo"},
        )
        assert "/100" in summary
        assert "priority" in summary.lower()


# ---------------------------------------------------------------------------
# Salesforce tool tests (mocked)
# ---------------------------------------------------------------------------

class TestSalesforceTools:
    """Tests for Salesforce create_lead and create_transcript_task with mocked API."""

    @pytest.mark.asyncio
    async def test_create_lead_success(self):
        mock_sf = MagicMock()
        mock_sf.Lead.create.return_value = {"success": True, "id": "00Q000000000001"}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_lead

            lead_id = await create_lead(
                lead_data={
                    "first_name": "Sarah",
                    "last_name": "Chen",
                    "email": "sarah@acme.com",
                    "company": "Acme Corp",
                },
                qualification_data={
                    "budget_range": "$50K-$100K",
                    "pain_points": ["slow CRM", "manual reporting"],
                },
                lead_score=72,
                description="Test lead",
            )

        assert lead_id == "00Q000000000001"

        # Verify the payload sent to Salesforce
        call_args = mock_sf.Lead.create.call_args[0][0]
        assert call_args["FirstName"] == "Sarah"
        assert call_args["LastName"] == "Chen"
        assert call_args["Email"] == "sarah@acme.com"
        assert call_args["LeadSource"] == "Web Chat"
        assert call_args["Lead_Score__c"] == 72
        assert call_args["Budget_Range__c"] == "$50K-$100K"
        assert "slow CRM" in call_args["Pain_Points__c"]

    @pytest.mark.asyncio
    async def test_create_lead_defaults_last_name(self):
        mock_sf = MagicMock()
        mock_sf.Lead.create.return_value = {"success": True, "id": "00Q000000000002"}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_lead

            await create_lead(
                lead_data={"email": "test@test.com"},
                qualification_data={},
            )

        call_args = mock_sf.Lead.create.call_args[0][0]
        assert call_args["LastName"] == "Unknown"
        assert call_args["Company"] == "Unknown"

    @pytest.mark.asyncio
    async def test_create_lead_failure_raises(self):
        mock_sf = MagicMock()
        mock_sf.Lead.create.return_value = {
            "success": False,
            "errors": [{"message": "Required field missing"}],
        }

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_lead

            with pytest.raises(RuntimeError, match="Salesforce Lead creation failed"):
                await create_lead(
                    lead_data={},
                    qualification_data={},
                )

    @pytest.mark.asyncio
    async def test_create_transcript_task_success(self):
        mock_sf = MagicMock()
        mock_sf.Task.create.return_value = {"success": True, "id": "00T000000000001"}
        mock_sf.Lead.update.return_value = None

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_transcript_task

            task_id = await create_transcript_task(
                lead_id="00Q000000000001",
                transcript="Visitor: Hi\nAlex: Welcome!",
            )

        assert task_id == "00T000000000001"

        call_args = mock_sf.Task.create.call_args[0][0]
        assert call_args["WhoId"] == "00Q000000000001"
        assert "AI Chat Transcript" in call_args["Subject"]
        assert call_args["Status"] == "Completed"

        # Verify lead was updated with transcript ID
        mock_sf.Lead.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_task_failure_raises(self):
        mock_sf = MagicMock()
        mock_sf.Task.create.return_value = {
            "success": False,
            "errors": [{"message": "Error"}],
        }

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_transcript_task

            with pytest.raises(RuntimeError, match="Task creation failed"):
                await create_transcript_task(
                    lead_id="00Q000000000001",
                    transcript="test",
                )

    # A result Salesforce reports as failed: its errors' messages can repeat a lead
    # value, so the raised text keeps each error's errorCode and field names only.

    @pytest.mark.asyncio
    async def test_a_failed_lead_result_raises_without_salesforces_message(self):
        mock_sf = MagicMock()
        mock_sf.Lead.create.return_value = {
            "success": False,
            "errors": [
                {
                    "message": "Company: data value too large: Analytical Engines",
                    "errorCode": "STRING_TOO_LONG",
                    "fields": ["Company"],
                }
            ],
        }

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_lead

            with pytest.raises(RuntimeError) as failure:
                await create_lead(lead_data={"company": "Analytical Engines"}, qualification_data={})

        assert str(failure.value) == (
            "Salesforce Lead creation failed: "
            "[{'errorCode': 'STRING_TOO_LONG', 'fields': ['Company']}]"
        )

    @pytest.mark.asyncio
    async def test_a_failed_task_result_raises_without_salesforces_message(self):
        mock_sf = MagicMock()
        mock_sf.Task.create.return_value = {
            "success": False,
            "errors": [
                {
                    "message": "Description: data value too large: Visitor: I'm Augusta Lovelace",
                    "errorCode": "STRING_TOO_LONG",
                    "fields": ["Description"],
                }
            ],
        }

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import create_transcript_task

            with pytest.raises(RuntimeError) as failure:
                await create_transcript_task(lead_id="00Q000000000001", transcript="test")

        assert str(failure.value) == (
            "Salesforce Task creation failed: "
            "[{'errorCode': 'STRING_TOO_LONG', 'fields': ['Description']}]"
        )

    # The write's log lines, down to DEBUG, name fields and lengths, never values.

    @pytest.mark.asyncio
    async def test_create_lead_logs_no_lead_values(self, caplog):
        mock_sf = MagicMock()
        mock_sf.Lead.create.return_value = {"success": True, "id": "00Q000000000001"}
        lead_data = {
            "first_name": "Augusta",
            "last_name": "Lovelace",
            "email": "ada@acme-corp.example",
            "company": "Analytical Engines",
            "phone": "(210) 555-0123",
        }

        with (
            caplog.at_level(logging.DEBUG, logger="app.tools.salesforce"),
            patch("app.tools.salesforce._get_sf_client", return_value=mock_sf),
        ):
            from app.tools.salesforce import create_lead

            await create_lead(
                lead_data=lead_data,
                qualification_data={"pain_points": ["slow reporting"]},
                description="Wants a demo next week.",
            )

        assert "Creating Salesforce Lead" in caplog.text
        for value in (*lead_data.values(), "slow reporting", "Wants a demo next week."):
            assert value not in caplog.text
        assert "Lead payload fields: ['Company', 'Description', 'Email'" in caplog.text

    @pytest.mark.asyncio
    async def test_create_transcript_task_logs_no_transcript(self, caplog):
        mock_sf = MagicMock()
        mock_sf.Task.create.return_value = {"success": True, "id": "00T000000000001"}
        transcript = "Visitor: reach me at ada@acme-corp.example or (210) 555-0123"

        with (
            caplog.at_level(logging.DEBUG, logger="app.tools.salesforce"),
            patch("app.tools.salesforce._get_sf_client", return_value=mock_sf),
        ):
            from app.tools.salesforce import create_transcript_task

            await create_transcript_task(lead_id="00Q000000000001", transcript=transcript)

        assert "Creating Salesforce Task" in caplog.text
        assert "ada@acme-corp.example" not in caplog.text
        assert "555-0123" not in caplog.text
        assert f"Task payload: transcript_len={len(transcript)}" in caplog.text

    # A Salesforce error's own text quotes the request URL and Salesforce's reply,
    # so these warnings log its class, status, errorCodes and field names only.

    @pytest.mark.asyncio
    async def test_a_failed_transcript_id_update_logs_no_salesforce_text(self, caplog):
        from simple_salesforce.exceptions import SalesforceMalformedRequest

        mock_sf = MagicMock()
        mock_sf.Task.create.return_value = {"success": True, "id": "00T000000000001"}
        mock_sf.Lead.update.side_effect = SalesforceMalformedRequest(
            "https://example.my.salesforce.com/services/data/v59.0/sobjects/Lead/00Q000000000001",
            400,
            "Lead",
            [
                {
                    "message": "Augusta Lovelace (Analytical Engines) failed a validation rule",
                    "errorCode": "FIELD_CUSTOM_VALIDATION_EXCEPTION",
                    "fields": ["Chat_Transcript_ID__c"],
                }
            ],
        )

        with (
            caplog.at_level(logging.WARNING, logger="app.tools.salesforce"),
            patch("app.tools.salesforce._get_sf_client", return_value=mock_sf),
        ):
            from app.tools.salesforce import create_transcript_task

            task_id = await create_transcript_task(lead_id="00Q000000000001", transcript="hi")

        assert task_id == "00T000000000001"  # still non-fatal
        assert (
            "Failed to update Chat_Transcript_ID__c on Lead 00Q000000000001 (non-fatal)"
            in caplog.text
        )
        for value in ("Augusta", "Lovelace", "Analytical Engines"):
            assert value not in caplog.text
        assert "SalesforceMalformedRequest status=400" in caplog.text
        assert (
            "{'errorCode': 'FIELD_CUSTOM_VALIDATION_EXCEPTION', 'fields': ['Chat_Transcript_ID__c']}"
            in caplog.text
        )

    @pytest.mark.asyncio
    async def test_a_failed_delete_logs_no_salesforce_text(self, caplog):
        from simple_salesforce.exceptions import SalesforceMalformedRequest

        mock_sf = MagicMock()
        mock_sf.Lead.delete.side_effect = SalesforceMalformedRequest(
            "https://example.my.salesforce.com/services/data/v59.0/sobjects/Lead/00Q000000000001",
            400,
            "Lead",
            [
                {
                    "message": "Your attempt to delete Augusta Lovelace could not be completed",
                    "errorCode": "DELETE_FAILED",
                }
            ],
        )

        with (
            caplog.at_level(logging.WARNING, logger="app.tools.salesforce"),
            patch("app.tools.salesforce._get_sf_client", return_value=mock_sf),
        ):
            from app.tools.salesforce import delete_record

            assert await delete_record("Lead", "00Q000000000001") is False

        assert "Failed to delete Lead 00Q000000000001" in caplog.text
        assert "Augusta" not in caplog.text and "Lovelace" not in caplog.text
        assert "SalesforceMalformedRequest status=400" in caplog.text
        assert "{'errorCode': 'DELETE_FAILED', 'fields': None}" in caplog.text


class TestSalesforceErrorSummary:
    """salesforce_error_summary: a Salesforce error as its class, status, errorCodes and field names."""

    @staticmethod
    def _error(content):
        from simple_salesforce.exceptions import SalesforceMalformedRequest

        return SalesforceMalformedRequest(
            "https://example.my.salesforce.com/services/data/v59.0/query/?q=SELECT+Id+FROM+Lead"
            "+WHERE+Email+%3D+%27ada%40acme-corp.example%27",
            400,
            "query",
            content,
        )

    def test_names_the_class_status_error_codes_and_fields(self):
        from app.tools.salesforce import salesforce_error_summary

        summary = salesforce_error_summary(
            self._error(
                [
                    {
                        "message": "Company: data value too large: Acme",
                        "errorCode": "STRING_TOO_LONG",
                        "fields": ["Company"],
                    }
                ]
            )
        )

        assert summary == (
            "SalesforceMalformedRequest status=400 "
            "errors=[{'errorCode': 'STRING_TOO_LONG', 'fields': ['Company']}]"
        )

    def test_a_reply_that_is_not_a_list_of_errors_gives_no_error_codes(self):
        """A proxy's HTML error page: simple_salesforce keeps a body that isn't JSON as text."""
        from app.tools.salesforce import salesforce_error_summary

        summary = salesforce_error_summary(
            self._error("<html>Service Unavailable for ada@acme-corp.example</html>")
        )

        assert summary == "SalesforceMalformedRequest status=400 errors=[]"

    def test_any_other_exception_has_no_summary(self):
        from app.tools.salesforce import salesforce_error_summary

        assert salesforce_error_summary(ConnectionError("Salesforce unreachable")) is None

    def test_a_salesforce_error_in_the_chain_is_summarised_under_the_raised_class(self):
        """A traceback would print the chained error's text, so the chain is searched too."""
        from app.tools.salesforce import salesforce_error_summary

        try:
            try:
                raise self._error([{"message": "Session expired", "errorCode": "INVALID_SESSION_ID"}])
            except Exception as expired:
                raise ConnectionError("token endpoint unreachable") from expired
        except ConnectionError as exc:
            summary = salesforce_error_summary(exc)

        assert summary == (
            "ConnectionError after SalesforceMalformedRequest status=400 "
            "errors=[{'errorCode': 'INVALID_SESSION_ID', 'fields': None}]"
        )

    def test_a_cycle_in_the_chain_ends_the_search(self):
        from app.tools.salesforce import salesforce_error_summary

        first, second = ValueError("first"), KeyError("second")
        first.__context__, second.__context__ = second, first

        assert salesforce_error_summary(first) is None


# ---------------------------------------------------------------------------
# Lead dedup tests (PR 2 C3)
# ---------------------------------------------------------------------------

class TestFindLeadByEmail:
    """find_lead_by_email returns an existing Lead Id or None."""

    @pytest.mark.asyncio
    async def test_returns_existing_id(self):
        mock_sf = MagicMock()
        mock_sf.query.return_value = {"records": [{"Id": "00Qexisting00001"}]}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import find_lead_by_email

            assert await find_lead_by_email("dup@acme.com") == "00Qexisting00001"

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self):
        mock_sf = MagicMock()
        mock_sf.query.return_value = {"records": []}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import find_lead_by_email

            assert await find_lead_by_email("none@acme.com") is None

    @pytest.mark.asyncio
    async def test_empty_email_skips_query(self):
        mock_sf = MagicMock()

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            from app.tools.salesforce import find_lead_by_email

            assert await find_lead_by_email("") is None

        mock_sf.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_found_lead_is_logged_by_id_without_the_email(self, caplog):
        mock_sf = MagicMock()
        mock_sf.query.return_value = {"records": [{"Id": "00Qexisting00001"}]}

        with (
            caplog.at_level(logging.DEBUG, logger="app.tools.salesforce"),
            patch("app.tools.salesforce._get_sf_client", return_value=mock_sf),
        ):
            from app.tools.salesforce import find_lead_by_email

            assert await find_lead_by_email("dup@acme.com") == "00Qexisting00001"

        assert "Found existing Lead 00Qexisting00001" in caplog.text
        assert "dup@acme.com" not in caplog.text


class TestSalesforceNodeDedup:
    """salesforce_node reuses an existing Lead instead of creating a duplicate."""

    @pytest.mark.asyncio
    async def test_reuses_existing_lead(self):
        from app.graph.nodes import salesforce_node
        from app.graph.state import create_initial_state

        mock_sf = MagicMock()
        mock_sf.query.return_value = {"totalSize": 1, "records": [{"Id": "00Qexisting00001"}]}
        mock_sf.Task.create.return_value = {"success": True, "id": "00Texisting00001"}
        mock_sf.Lead.update.return_value = None

        state = create_initial_state()
        state["lead_data"] = {"last_name": "Chen", "email": "dup@acme.com", "company": "Acme"}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            result = await salesforce_node(state)

        # No duplicate Lead created; existing Id reused for the Task.
        mock_sf.Lead.create.assert_not_called()
        assert result["salesforce_lead_id"] == "00Qexisting00001"
        assert result["salesforce_task_id"] == "00Texisting00001"
        assert mock_sf.Task.create.call_args[0][0]["WhoId"] == "00Qexisting00001"

    @pytest.mark.asyncio
    async def test_creates_lead_when_no_duplicate(self):
        from app.graph.nodes import salesforce_node
        from app.graph.state import create_initial_state

        mock_sf = MagicMock()
        mock_sf.query.return_value = {"totalSize": 0, "records": []}
        mock_sf.Lead.create.return_value = {"success": True, "id": "00Qnew00001"}
        mock_sf.Task.create.return_value = {"success": True, "id": "00Tnew00001"}
        mock_sf.Lead.update.return_value = None

        state = create_initial_state()
        state["lead_data"] = {"last_name": "New", "email": "fresh@acme.com", "company": "Acme"}

        with patch("app.tools.salesforce._get_sf_client", return_value=mock_sf):
            result = await salesforce_node(state)

        mock_sf.Lead.create.assert_called_once()
        assert result["salesforce_lead_id"] == "00Qnew00001"


# ---------------------------------------------------------------------------
# Salesforce auth timeout tests (PR 3 C2)
# ---------------------------------------------------------------------------

class _FakeResp:
    """Minimal stand-in for a requests.Response from the OAuth token endpoint."""

    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.headers = {"content-type": "application/json"}
        self.text = ""

    def json(self):
        return self._payload


def _set_sf_creds(monkeypatch):
    monkeypatch.setenv("SF_CLIENT_ID", "cid")
    monkeypatch.setenv("SF_CLIENT_SECRET", "csec")
    monkeypatch.setenv("SF_USERNAME", "user@example.com")
    monkeypatch.setenv("SF_PASSWORD", "pw")
    from app.config import get_settings

    get_settings.cache_clear()


_TOKEN_OK = {"instance_url": "https://example.my.salesforce.com", "access_token": "tok"}


class TestSalesforceAuthTimeout:
    """Both OAuth token POSTs must pass a timeout so auth can't hang forever."""

    def test_client_credentials_post_has_timeout(self, monkeypatch):
        _set_sf_creds(monkeypatch)
        import requests

        timeouts: list = []

        def fake_post(url, data=None, timeout=None, **kw):
            timeouts.append(timeout)
            return _FakeResp(200, _TOKEN_OK)

        monkeypatch.setattr(requests, "post", fake_post)

        from app.tools.salesforce import _get_sf_client, reset_sf_client

        reset_sf_client()
        _get_sf_client()
        assert timeouts == [30.0]

    def test_password_flow_post_has_timeout(self, monkeypatch):
        _set_sf_creds(monkeypatch)
        import requests

        timeouts: list = []

        def fake_post(url, data=None, timeout=None, **kw):
            timeouts.append(timeout)
            # First (client-credentials) call fails → fall through to password flow.
            if len(timeouts) == 1:
                return _FakeResp(400, {"error": "unsupported_grant_type"})
            return _FakeResp(200, _TOKEN_OK)

        monkeypatch.setattr(requests, "post", fake_post)

        from app.tools.salesforce import _get_sf_client, reset_sf_client

        reset_sf_client()
        _get_sf_client()
        assert timeouts == [30.0, 30.0]

    def test_timeout_env_override(self, monkeypatch):
        _set_sf_creds(monkeypatch)
        monkeypatch.setenv("SF_REQUEST_TIMEOUT", "7")
        from app.config import get_settings

        get_settings.cache_clear()

        import requests

        timeouts: list = []

        def fake_post(url, data=None, timeout=None, **kw):
            timeouts.append(timeout)
            return _FakeResp(200, _TOKEN_OK)

        monkeypatch.setattr(requests, "post", fake_post)

        from app.tools.salesforce import _get_sf_client, reset_sf_client

        reset_sf_client()
        _get_sf_client()
        assert timeouts == [7.0]


class TestSalesforceCallTimeout:
    """
    The lead lookup and the writes must pass a timeout too: simple_salesforce sets
    none, and a call that hangs never reaches the failed-write alert. Read at the
    HTTP adapter, the last step before the network.
    """

    @pytest.fixture
    def sent(self, monkeypatch, request) -> list[tuple[str, str, Any]]:
        """Each data call as (method, object, timeout). The param is the login flow that works."""
        import requests

        flow = getattr(request, "param", "client_credentials")
        calls: list[tuple[str, str, Any]] = []

        def token_reply(_url, data=None, **_kwargs):
            if data["grant_type"] == flow:
                return _FakeResp(200, _TOKEN_OK)
            return _FakeResp(400, {"error": "unsupported_grant_type"})

        def send(_adapter, prepared, timeout=None, **_kwargs):
            parts = prepared.path_url.split("?")[0].strip("/").split("/")
            calls.append((prepared.method, parts[4 if "sobjects" in parts else 3], timeout))
            response = requests.Response()
            response.status_code = 200
            reply = {"records": []} if prepared.method == "GET" else {"success": True, "id": "00Q1"}
            response._content = json.dumps(reply).encode()
            return response

        _set_sf_creds(monkeypatch)
        monkeypatch.setattr(requests, "post", token_reply)
        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
        return calls

    @staticmethod
    async def _look_up_and_write() -> None:
        from app.tools.salesforce import create_lead, create_transcript_task, find_lead_by_email

        await find_lead_by_email("ada@example.com")
        await create_lead({"last_name": "Lovelace", "company": "Acme"}, {})
        await create_transcript_task("00Q1", "Visitor: Hi")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sent", ["client_credentials", "password"], indirect=True)
    async def test_every_data_call_has_the_timeout(self, sent):
        await self._look_up_and_write()
        assert sent == [
            ("GET", "query", 30.0),
            ("POST", "Lead", 30.0),
            ("POST", "Task", 30.0),
            ("PATCH", "Lead", 30.0),  # the Task's Id on the Lead
        ]

    @pytest.mark.asyncio
    async def test_the_setting_reaches_the_data_calls(self, sent, monkeypatch):
        monkeypatch.setenv("SF_REQUEST_TIMEOUT", "7")
        from app.config import get_settings

        get_settings.cache_clear()
        await self._look_up_and_write()
        assert {timeout for *_, timeout in sent} == {7.0}
