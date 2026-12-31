#!/usr/bin/env python3
"""Every patches/*.patch must carry a usable git format-patch header.

scripts/apply.sh applies the series with `git am`, which needs an author, a date and a subject.
`git apply --check` does not look at them, so it cannot catch a damaged header.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

PATCHES = sorted((Path(__file__).resolve().parents[1] / "patches").glob("*.patch"))


def mailinfo(patch: Path) -> dict[str, str]:
    """Parse the header the way `git am` does."""
    with tempfile.TemporaryDirectory() as td, patch.open("rb") as f:
        out = subprocess.run(
            ["git", "mailinfo", f"{td}/msg", f"{td}/patch"],
            stdin=f, capture_output=True, check=True,
        ).stdout.decode("utf-8")
    return dict(ln.split(": ", 1) for ln in out.splitlines() if ": " in ln)


class PatchHeaderTest(unittest.TestCase):
    def test_series_is_not_empty(self) -> None:
        self.assertTrue(PATCHES)

    def test_git_am_header(self) -> None:
        for patch in PATCHES:
            with self.subTest(patch=patch.name):
                with patch.open(encoding="utf-8") as f:
                    self.assertRegex(f.readline(), r"^From [0-9a-f]{40} Mon Sep 17 00:00:00 2001$")
                info = mailinfo(patch)
                self.assertTrue(info.get("Author", "").strip(), "no author name")
                self.assertRegex(info.get("Email", ""), re.compile(r"^\S+@\S+$"), "no author email")
                self.assertTrue(info.get("Date", "").strip(), "no date")
                self.assertTrue(info.get("Subject", "").strip(), "no subject")


if __name__ == "__main__":
    unittest.main()
