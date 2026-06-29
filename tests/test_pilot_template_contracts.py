"""Tests for post-freeze S6 guardrails and O2-O5 receipt candidates."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from schema_contract import validate_contract


ROOT = Path(__file__).resolve().parents[1]
PILOT_SCHEMA = ROOT / "schemas" / "transport_pilot_review_packet.schema.json"
PILOT_FIXTURE = ROOT / "benchmarks" / "synthetic" / "transport-pilot-review" / "candidate_transport_pilot_review.json"
TEMPLATE_SCHEMA = ROOT / "schemas" / "template_maintenance_receipt.schema.json"
TEMPLATE_FIXTURE = ROOT / "benchmarks" / "synthetic" / "template-maintenance-receipt" / "candidate_template_receipt.json"
PUBLIC_FILES = (PILOT_SCHEMA, PILOT_FIXTURE, TEMPLATE_SCHEMA, TEMPLATE_FIXTURE)
PRIVATE_TOKENS = ("MoTe2", "MoTe\u2082", "Raman", "Nickelate", "nickelate", "KPFM", "BaiduSyncdisk", "finalwork")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate(schema_path: Path, data_path: Path) -> dict:
    schema = _load(schema_path)
    data = _load(data_path)
    errors = validate_contract(schema, data)
    if errors:
        details = "\n".join(f"{error.json_path}: {error.message}" for error in errors)
        raise AssertionError(details)
    return data


def _validation_errors(schema_path: Path, data: dict) -> list:
    schema = _load(schema_path)
    return validate_contract(schema, data)


def _assert_invalid(testcase: unittest.TestCase, schema_path: Path, data: dict, expected: str) -> None:
    errors = _validation_errors(schema_path, data)
    details = "\n".join(f"{error.json_path}: {error.message}" for error in errors)
    testcase.assertTrue(errors, "mutated fixture unexpectedly validated")
    testcase.assertIn(expected, details)


class TransportPilotReviewContractTests(unittest.TestCase):
    def test_candidate_transport_pilot_fixture_validates(self) -> None:
        packet = _validate(PILOT_SCHEMA, PILOT_FIXTURE)

        self.assertEqual(packet["schema_version"], 1)
        self.assertEqual(packet["status"], "candidate")
        self.assertEqual(packet["domain_profile"], "generic_low_temperature_transport_pilot")
        self.assertEqual(packet["depends_on"]["quality_baseline_status"], "candidate_runnable")
        self.assertEqual(packet["depends_on"]["provenance_core_status"], "candidate_runnable")
        checks = {check["check_id"] for check in packet["analysis_review_checks"]}
        self.assertTrue(
            {
                "contact_resistance",
                "symmetrization",
                "multi_carrier_fit",
                "carrier_density",
                "phase_boundary",
            }.issubset(checks)
        )
        mechanism_classes = {entry["mechanism_class"] for entry in packet["alternative_mechanism_table"]}
        self.assertEqual(mechanism_classes, {"intrinsic", "extrinsic", "instrumental"})

    def test_generalization_is_blocked_until_two_domains_are_stable(self) -> None:
        packet = _load(PILOT_FIXTURE)

        self.assertEqual(packet["generalization_status"], "blocked")
        self.assertEqual(packet["core_object_mutation"], "not_allowed")
        self.assertTrue(packet["requires_second_domain_review"])
        self.assertTrue(all(entry["status"] in {"candidate", "needs_human_review"} for entry in packet["domain_plugin_candidates"]))

    def test_transport_pilot_schema_rejects_unblocked_generalization(self) -> None:
        packet = copy.deepcopy(_load(PILOT_FIXTURE))
        packet["generalization_status"] = "allowed"

        _assert_invalid(self, PILOT_SCHEMA, packet, "'allowed' is not one of ['blocked']")

    def test_transport_pilot_schema_rejects_missing_second_domain_review(self) -> None:
        packet = copy.deepcopy(_load(PILOT_FIXTURE))
        packet["requires_second_domain_review"] = False

        _assert_invalid(self, PILOT_SCHEMA, packet, "True was expected")

    def test_transport_pilot_schema_rejects_core_object_mutation(self) -> None:
        packet = copy.deepcopy(_load(PILOT_FIXTURE))
        packet["core_object_mutation"] = "allowed"

        _assert_invalid(self, PILOT_SCHEMA, packet, "'allowed' is not one of ['not_allowed']")


class TemplateMaintenanceReceiptContractTests(unittest.TestCase):
    def test_candidate_template_receipt_fixture_validates(self) -> None:
        receipt = _validate(TEMPLATE_SCHEMA, TEMPLATE_FIXTURE)

        self.assertEqual(receipt["schema_version"], 1)
        self.assertEqual(receipt["status"], "candidate")
        self.assertEqual(receipt["template_version"], "v0.1-candidate")
        self.assertTrue(receipt["export_profile"]["requires_clean_history"])
        self.assertTrue(receipt["export_profile"]["requires_synthetic_examples"])
        self.assertTrue(receipt["sync_workflow"]["auditable"])
        self.assertTrue(receipt["sync_workflow"]["rollback_supported"])
        self.assertTrue(receipt["release_gate"]["requires_independent_tests"])
        self.assertTrue(receipt["release_gate"]["requires_sensitive_token_scan"])

    def test_template_receipt_blocks_private_export_and_auto_sync(self) -> None:
        receipt = _load(TEMPLATE_FIXTURE)

        self.assertEqual(receipt["private_history_policy"], "do_not_copy")
        self.assertEqual(receipt["private_content_policy"], "do_not_export")
        self.assertEqual(receipt["automatic_bidirectional_sync"], "not_allowed")
        self.assertEqual(receipt["template_repo_private_repo_access"], "not_allowed")
        self.assertEqual(receipt["method_asset_promotion"], "accepted_or_reviewed_only")
        self.assertTrue(all(item["status"] == "candidate" for item in receipt["sync_receipts"]))

    def test_template_receipt_schema_rejects_automatic_bidirectional_sync(self) -> None:
        receipt = copy.deepcopy(_load(TEMPLATE_FIXTURE))
        receipt["automatic_bidirectional_sync"] = "allowed"

        _assert_invalid(self, TEMPLATE_SCHEMA, receipt, "'allowed' is not one of ['not_allowed']")

    def test_template_receipt_schema_rejects_template_repo_private_access(self) -> None:
        receipt = copy.deepcopy(_load(TEMPLATE_FIXTURE))
        receipt["template_repo_private_repo_access"] = "allowed"

        _assert_invalid(self, TEMPLATE_SCHEMA, receipt, "'allowed' is not one of ['not_allowed']")

    def test_template_receipt_schema_rejects_private_content_export(self) -> None:
        receipt = copy.deepcopy(_load(TEMPLATE_FIXTURE))
        receipt["private_content_policy"] = "export_allowed"

        _assert_invalid(self, TEMPLATE_SCHEMA, receipt, "'export_allowed' is not one of ['do_not_export']")

    def test_template_receipt_schema_rejects_private_history_copy(self) -> None:
        receipt = copy.deepcopy(_load(TEMPLATE_FIXTURE))
        receipt["private_history_policy"] = "copy_allowed"

        _assert_invalid(self, TEMPLATE_SCHEMA, receipt, "'copy_allowed' is not one of ['do_not_copy']")

    def test_template_receipt_schema_accepts_v0_1_released(self) -> None:
        """v0.1 release form must validate: status=released, template_version=v0.1,
        and at least one sync_receipts[] entry with status=released."""
        receipt = copy.deepcopy(_load(TEMPLATE_FIXTURE))
        receipt["status"] = "released"
        receipt["template_version"] = "v0.1"
        receipt["sync_receipts"] = [
            {
                "receipt_entry_id": "sync-receipt-released-A",
                "summary": "Initial v0.1 export to public template repository.",
                "status": "released",
            }
        ]
        errors = _validation_errors(TEMPLATE_SCHEMA, receipt)
        details = "\n".join(f"{error.json_path}: {error.message}" for error in errors)
        self.assertEqual(errors, [], f"v0.1 released receipt unexpectedly invalid:\n{details}")

    def test_public_contract_files_do_not_contain_private_tokens(self) -> None:
        matches: list[str] = []
        for path in PUBLIC_FILES:
            text = path.read_text(encoding="utf-8")
            for token in PRIVATE_TOKENS:
                if token in text:
                    matches.append(f"{path.relative_to(ROOT)} contains {token}")

        self.assertEqual(matches, [])


if __name__ == "__main__":
    unittest.main()
