"""Test the Brevo marketing backend."""

import logging

import pytest
import responses
from responses import matchers

from lasuite.marketing.backends import ContactData
from lasuite.marketing.backends.brevo import BrevoBackend, _scrub_brevo_payload
from lasuite.marketing.exceptions import ContactCreationError


@responses.activate
def test_create_contact_success_without_existing_brevo_contact():
    """Test successful contact creation."""
    responses.add(
        responses.GET,
        "https://api.brevo.com/v3/contacts/test%40example.com?identifierType=email_id",
        status=404,
    )

    responses.add(
        responses.POST,
        "https://api.brevo.com/v3/contacts",
        headers={"api-key": "test-api-key"},
        json={
            "id": "test-id",
        },
        status=201,
        match=[
            matchers.json_params_matcher(
                {
                    "email": "test@example.com",
                    "updateEnabled": True,
                    "listIds": [1, 2, 3],
                    "attributes": {"source": "test", "first_name": "Test"},
                }
            )
        ],
    )

    valid_contact_data = ContactData(
        email="test@example.com",
        attributes={"first_name": "Test"},
        list_ids=[1, 2],
        update_enabled=True,
    )

    brevo_service = BrevoBackend(
        api_key="test-api-key",
        api_contact_list_ids=[1, 2, 3],
        api_contact_attributes={"source": "test"},
    )

    response = brevo_service.create_or_update_contact(valid_contact_data)

    assert response == {"id": "test-id"}


@responses.activate
def test_create_contact_success_with_existing_brevo_contact():
    """Test successful contact creation."""
    responses.add(
        responses.GET,
        "https://api.brevo.com/v3/contacts/test%40example.com?identifierType=email_id",
        status=200,
        json={"id": "test-id", "listIds": [4, 5]},
    )

    responses.add(
        responses.POST,
        "https://api.brevo.com/v3/contacts",
        headers={"api-key": "test-api-key"},
        json={"id": "test-id"},
        status=201,
        match=[
            matchers.json_params_matcher(
                {
                    "email": "test@example.com",
                    "updateEnabled": True,
                    "listIds": [1, 2, 3, 4, 5],
                    "attributes": {"source": "test", "first_name": "Test"},
                }
            )
        ],
    )

    valid_contact_data = ContactData(
        email="test@example.com",
        attributes={"first_name": "Test"},
        list_ids=[1, 2],
        update_enabled=True,
    )

    brevo_service = BrevoBackend(
        api_key="test-api-key",
        api_contact_list_ids=[1, 2, 3],
        api_contact_attributes={"source": "test"},
    )

    response = brevo_service.create_or_update_contact(valid_contact_data)

    assert response == {"id": "test-id"}


@responses.activate
def test_create_contact_api_error():
    """Test contact creation API error handling."""
    responses.add(
        responses.GET,
        "https://api.brevo.com/v3/contacts/test%40example.com?identifierType=email_id",
        status=404,
    )

    responses.add(
        responses.POST,
        "https://api.brevo.com/v3/contacts",
        headers={"api-key": "test-api-key"},
        json={"id": "test-id"},
        status=400,
        match=[
            matchers.json_params_matcher(
                {
                    "email": "test@example.com",
                    "updateEnabled": True,
                    "listIds": [1, 2, 3],
                    "attributes": {"source": "test", "first_name": "Test"},
                }
            )
        ],
    )

    valid_contact_data = ContactData(
        email="test@example.com",
        attributes={"first_name": "Test"},
        list_ids=[1, 2],
        update_enabled=True,
    )

    brevo_service = BrevoBackend(
        api_key="test-api-key",
        api_contact_list_ids=[1, 2, 3],
        api_contact_attributes={"source": "test"},
    )

    with pytest.raises(ContactCreationError, match="Failed to create contact in Brevo"):
        brevo_service.create_or_update_contact(valid_contact_data)


# ---------------------------------------------------------------------------
# C.1 — `print(payload)` PII leak → `logger.debug(scrubbed)` regression tests
# ---------------------------------------------------------------------------


def test_c1_scrub_brevo_payload_redacts_pii():
    """The scrubber must remove direct identifiers and the free-form attrs."""
    payload = {
        "email": "x@y.test",
        "EMAIL": "X@Y.test",
        "FIRSTNAME": "Alice",
        "LASTNAME": "Doe",
        "updateEnabled": True,
        "listIds": [1, 2],
        "attributes": {"FOO": "bar", "phone": "0600000000"},
    }
    scrubbed = _scrub_brevo_payload(payload)

    serialized = repr(scrubbed)
    # No PII value must survive in the scrubbed dict.
    for pii in ("x@y.test", "X@Y.test", "Alice", "Doe", "bar", "0600000000"):
        assert pii not in serialized, f"PII value {pii!r} leaked: {serialized}"

    # Operational fields are preserved (debug output must remain useful).
    assert scrubbed["updateEnabled"] is True
    assert scrubbed["listIds"] == [1, 2]


def test_c1_scrub_brevo_payload_handles_non_dict():
    """Non-dict input is returned untouched (defensive)."""
    assert _scrub_brevo_payload("not a dict") == "not a dict"
    assert _scrub_brevo_payload(None) is None


@responses.activate
def test_c1_create_or_update_logs_scrubbed_payload(caplog):
    """Calling create_or_update_contact must not print PII anywhere."""
    responses.add(
        responses.GET,
        "https://api.brevo.com/v3/contacts/test%40example.com?identifierType=email_id",
        status=404,
    )
    responses.add(
        responses.POST,
        "https://api.brevo.com/v3/contacts",
        json={"id": "x"},
        status=201,
    )

    backend = BrevoBackend(
        api_key="test-api-key",
        api_contact_list_ids=[1],
        api_contact_attributes={},
    )
    contact = ContactData(
        email="test@example.com",
        attributes={"FIRSTNAME": "Alice"},
        list_ids=[],
        update_enabled=True,
    )

    with caplog.at_level(logging.DEBUG, logger="lasuite.marketing.backends.brevo"):
        backend.create_or_update_contact(contact)

    debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
    # We must have logged something at DEBUG (the scrubbed payload).
    assert debug_records, "Expected at least one DEBUG record from brevo backend"
    joined = " ".join(r.getMessage() for r in debug_records)
    assert "test@example.com" not in joined
    assert "Alice" not in joined
