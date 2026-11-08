"""Unit tests for TraceWeaver preprocessing pipeline, schema validation, and normalization."""

import gzip
import json
from pathlib import Path
import pytest

from src.data.schema import LabelCategory, ProcessedAuthEvent
from src.data.normalizer import (
    normalize_computer_id,
    normalize_user_id,
    normalize_timestamp,
    is_machine_account,
)
from src.data.preprocessor import DataPreprocessor


@pytest.fixture
def test_preprocessor(tmp_path):
    """Fixture providing an initialized DataPreprocessor with a mock redteam file."""
    rt_file = tmp_path / "mock_redteam.txt.gz"
    with gzip.open(rt_file, "wt", encoding="utf-8") as f:
        # Cross-host lateral movement: C1 -> C2
        f.write("1000,U99@DOM1,C1,C2\n")
        # Same-host local compromise: C2 -> C2
        f.write("2000,U99@DOM1,C2,C2\n")

    prep = DataPreprocessor(
        filter_machine_accounts=True,
        deduplicate_events=True,
    )
    prep.load_redteam_ground_truth(rt_file)
    return prep


def test_entity_normalization():
    """Verify consistent uppercase normalization of hosts and users."""
    assert normalize_computer_id("c1065") == "C1065"
    assert normalize_computer_id(" C2240 ") == "C2240"
    assert normalize_computer_id("") == "UNKNOWN_COMPUTER"

    assert normalize_user_id("u123@dom1") == "U123@DOM1"
    assert normalize_user_id(" U99@DOM2 ") == "U99@DOM2"
    assert normalize_user_id("SYSTEM") == "SYSTEM"


def test_machine_account_detection():
    """Verify machine account detection across standalone and domain-suffixed formats."""
    assert is_machine_account("C1234$@DOM1") is True
    assert is_machine_account("C554$") is True
    assert is_machine_account("U1234@DOM1") is False
    assert is_machine_account("ADMINISTRATOR") is False


def test_timestamp_normalization():
    """Verify timestamp decomposition into day, hour, minute, and second."""
    # Day 1, hour 0, minute 10, second 0
    t, day, hour, minute, sec = normalize_timestamp(601)
    assert t == 601
    assert day == 1
    assert hour == 0
    assert minute == 10
    assert sec == 600

    # Exactly start of Day 2 (86401 seconds)
    t2, day2, hour2, minute2, sec2 = normalize_timestamp(86401)
    assert day2 == 2
    assert hour2 == 0
    assert minute2 == 0
    assert sec2 == 0


def test_schema_validation_malformed_lines(test_preprocessor):
    """Verify malformed records (wrong field count or invalid timestamp) are flagged."""
    # Fewer than 9 columns
    res1 = test_preprocessor.process_raw_line(1, "100,U1@DOM1,C1,C2")
    assert res1 is None
    assert test_preprocessor.report.schema_errors_count == 1

    # Non-integer timestamp
    res2 = test_preprocessor.process_raw_line(2, "INVALID,U1@DOM1,U1@DOM1,C1,C2,Kerberos,Network,LogOn,Success")
    assert res2 is None
    assert test_preprocessor.report.schema_errors_count == 2


def test_machine_account_filtering(test_preprocessor):
    """Verify automated machine account logons are filtered when configured."""
    line = "500,C554$@DOM1,C554$@DOM1,C554,C554,Negotiate,Batch,LogOn,Success"
    res = test_preprocessor.process_raw_line(1, line)
    assert res is None
    assert test_preprocessor.report.filtered_records_count == 1


def test_duplicate_event_detection(test_preprocessor):
    """Verify that identical events within deduplication window are dropped."""
    line = "100,U1@DOM1,U1@DOM1,C1,C5,Kerberos,Network,LogOn,Success"
    res1 = test_preprocessor.process_raw_line(1, line)
    assert res1 is not None

    res2 = test_preprocessor.process_raw_line(2, line)
    assert res2 is None
    assert test_preprocessor.report.duplicate_records_count == 1


def test_label_categorization_and_provenance(test_preprocessor):
    """Verify fine-grained label distinction and provenance attachment."""
    # 1. Confirmed cross-host lateral movement (matches red team: 1000, U99@DOM1, C1, C2)
    lm_line = "1000,U99@DOM1,U99@DOM1,C1,C2,Kerberos,Network,LogOn,Success"
    ev_lm = test_preprocessor.process_raw_line(10, lm_line)
    assert ev_lm is not None
    assert ev_lm.label_category == LabelCategory.CONFIRMED_LATERAL_MOVEMENT
    assert ev_lm.is_lateral_movement is True
    assert ev_lm.binary_label == 1
    assert "redteam_exact_4tuple_cross_host" in ev_lm.label_rule
    assert ev_lm.matched_redteam_record is not None
    assert ev_lm.record_id == "auth.txt.gz:10"

    # 2. Local compromise (matches red team: 2000, U99@DOM1, C2, C2)
    local_line = "2000,U99@DOM1,U99@DOM1,C2,C2,Kerberos,Interactive,LogOn,Success"
    ev_local = test_preprocessor.process_raw_line(20, local_line)
    assert ev_local is not None
    assert ev_local.label_category == LabelCategory.OTHER_MALICIOUS
    assert ev_local.is_lateral_movement is False
    assert ev_local.binary_label == 1

    # 3. Ambiguous collateral context (benign user on compromised host C2 during attack time)
    ambig_line = "1500,U2@DOM1,U2@DOM1,C2,C2,Kerberos,Network,LogOn,Success"
    ev_ambig = test_preprocessor.process_raw_line(30, ambig_line)
    assert ev_ambig is not None
    assert ev_ambig.label_category == LabelCategory.AMBIGUOUS_COMPROMISED_CONTEXT
    assert ev_ambig.binary_label == 0

    # 4. Normal benign event on uncompromised hosts
    benign_line = "3000,U10@DOM1,U10@DOM1,C88,C99,Kerberos,Network,LogOn,Success"
    ev_benign = test_preprocessor.process_raw_line(40, benign_line)
    assert ev_benign is not None
    assert ev_benign.label_category == LabelCategory.BENIGN
    assert ev_benign.binary_label == 0


def test_missing_value_analysis(test_preprocessor):
    """Verify tracking of unknown / missing attributes represented as '?'."""
    line = "4000,U1@DOM1,U1@DOM1,C1,C2,?,?,LogOn,Success"
    ev = test_preprocessor.process_raw_line(50, line)
    assert ev is not None
    assert "auth_type" in ev.missing_fields
    assert "logon_type" in ev.missing_fields
    assert test_preprocessor.report.missing_by_field["auth_type"] >= 1
    assert test_preprocessor.report.missing_by_field["logon_type"] >= 1

