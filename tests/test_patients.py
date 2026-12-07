"""Unit tests: patient IDs are parsed correctly from every naming pattern seen in the dataset."""

import pytest

from src.data.patients import parse_patient_id


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("person100_bacteria_475.jpeg", "person100"),
        ("person10_virus_35.jpeg", "person10"),
        ("person447_virus_921_1.jpeg", "person447"),  # rare extra suffix
        ("IM-0011-0001-0002.jpeg", "IM-0011"),
        ("IM-0001-0001.jpeg", "IM-0001"),
        ("NORMAL2-IM-0173-0001-0001.jpeg", "NORMAL2-IM-0173"),
        ("NORMAL2-IM-0007-0001.jpeg", "NORMAL2-IM-0007"),
    ],
)
def test_known_patterns(filename, expected):
    assert parse_patient_id(filename) == expected


def test_second_batch_prefix_is_a_different_patient():
    # Assumption documented in the data card: NORMAL2- has its own numbering.
    assert parse_patient_id("NORMAL2-IM-0173-0001.jpeg") != parse_patient_id("IM-0173-0001.jpeg")


@pytest.mark.parametrize("filename", ["scan_001.jpeg", "person_bacteria_1.jpeg", "IM0011.jpeg", ".DS_Store"])
def test_unknown_patterns_return_none(filename):
    assert parse_patient_id(filename) is None
