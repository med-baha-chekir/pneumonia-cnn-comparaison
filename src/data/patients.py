"""Patient IDs from file names (step 1.5).

Naming patterns found in the dataset (checked on all 5,856 images, 0 unparseable):

    PNEUMONIA  person100_bacteria_475.jpeg      -> person100
               person447_virus_921_1.jpeg       -> person447
    NORMAL     IM-0011-0001-0002.jpeg           -> IM-0011
               NORMAL2-IM-0173-0001.jpeg        -> NORMAL2-IM-0173

Assumption (documented in the data card): the `NORMAL2-` prefix marks a second batch with its own
numbering, so NORMAL2-IM-0173 and IM-0173 are different people.
"""

from __future__ import annotations

import re

_RULES = (
    re.compile(r"^(person\d+)_(?:bacteria|virus)_\d+"),
    re.compile(r"^((?:NORMAL\d+-)?IM-\d+)-\d+"),
)


def parse_patient_id(filename: str) -> str | None:
    """Return the patient ID encoded in a file name, or None if no known pattern matches."""
    for rule in _RULES:
        match = rule.match(filename)
        if match:
            return match.group(1)
    return None
