"""Secret hygiene: no token or password may ever reach Git (this repository is public).
We check, ourselves:
  1. the files that hold secrets are git-ignored;
  2. no tracked file assigns a long value to a secret-looking name.
"""

import re
import subprocess

import pytest

SECRET_HOLDERS = [
    ".env",
    ".env.local",
    "kaggle.json",
    "data/raw/x.jpeg",
    "mlruns/mlflow.db",
]
ASSIGNMENT = re.compile(
    r"(DAGSHUB_TOKEN|KAGGLE_API_TOKEN|KAGGLE_KEY|MLFLOW_TRACKING_PASSWORD|GITHUB_TOKEN|"
    r"access_key_id|secret_access_key|password)\s*[=:]\s*[\"']?[A-Za-z0-9_\-]{20,}",
    re.IGNORECASE,
)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


@pytest.mark.parametrize("path", SECRET_HOLDERS)
def test_secret_holding_files_are_git_ignored(path):
    assert git("check-ignore", "-q", path).returncode == 0, f"{path} is NOT ignored by git"


def test_no_tracked_file_assigns_a_secret_value():
    tracked = git("ls-files").stdout.split()
    offenders = []
    for name in tracked:
        if name.endswith((".png", ".jpeg", ".jpg", ".ipynb_checkpoints")):
            continue
        try:
            text = open(name, encoding="utf-8").read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        offenders += [f"{name}: {m.group(1)}" for m in ASSIGNMENT.finditer(text)]
    assert not offenders, offenders


def test_the_pattern_catches_a_fake_leak():
    # Built at runtime: a literal fake token here would make this very file fail the check above.
    fake_value = "0123456789abcdef" * 3
    assert ASSIGNMENT.search(f'DAGSHUB_TOKEN="{fake_value}"')
    assert not ASSIGNMENT.search("DAGSHUB_TOKEN=")  # empty template line in .env.example is fine
