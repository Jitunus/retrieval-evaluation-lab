"""Tests for the CLI comparison tool and regression exit codes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli import run

REPO_ROOT = Path(__file__).resolve().parent.parent


class CliTests(unittest.TestCase):
    def test_run_sorts_regressions_first_and_preserves_rankings(self) -> None:
        result = run(
            {"q1": ["b", "a"], "q2": ["a", "b"]},
            {"q1": ["a", "b"], "q2": ["b", "a"]},
            {"q1": {"a": 3, "b": 0}, "q2": {"a": 3, "b": 0}},
            k=2,
        )
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["cutoff"], 2)
        self.assertEqual(result["regressions"], 1)
        self.assertEqual(result["deltas"][0]["query"], "q2")
        self.assertLess(result["deltas"][0]["delta_ndcg"], 0)
        self.assertEqual(result["deltas"][0]["before"], ["a", "b"])
        self.assertEqual(result["deltas"][0]["after"], ["b", "a"])

    def test_cli_writes_report_and_returns_exit_one_on_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            baseline = tmp_path / "baseline.json"
            candidate = tmp_path / "candidate.json"
            judgments = tmp_path / "judgments.json"
            out_path = tmp_path / "nested" / "report.json"

            baseline.write_text(json.dumps({"q1": ["a", "b"]}), encoding="utf-8")
            candidate.write_text(json.dumps({"q1": ["b", "a"]}), encoding="utf-8")
            judgments.write_text(json.dumps({"q1": {"a": 3, "b": 0}}), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "cli.py"),
                    str(baseline),
                    str(candidate),
                    str(judgments),
                    "--k",
                    "2",
                    "--out",
                    str(out_path),
                    "--fail-on-regression",
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )

            self.assertEqual(proc.returncode, 1)
            self.assertTrue(out_path.exists())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, json.loads(proc.stdout))
            self.assertEqual(saved["regressions"], 1)

    def test_cli_returns_zero_without_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            baseline = tmp_path / "baseline.json"
            candidate = tmp_path / "candidate.json"
            judgments = tmp_path / "judgments.json"

            baseline.write_text(json.dumps({"q1": ["b", "a"]}), encoding="utf-8")
            candidate.write_text(json.dumps({"q1": ["a", "b"]}), encoding="utf-8")
            judgments.write_text(json.dumps({"q1": {"a": 3, "b": 0}}), encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "cli.py"),
                    str(baseline),
                    str(candidate),
                    str(judgments),
                    "--k",
                    "2",
                    "--fail-on-regression",
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )

            self.assertEqual(proc.returncode, 0)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["regressions"], 0)

    def test_cli_reports_missing_file_and_invalid_json_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing = tmp_path / "missing.json"
            bad_json = tmp_path / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")

            proc_missing = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "cli.py"),
                    str(missing),
                    str(missing),
                    str(missing),
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc_missing.returncode, 2)
            self.assertIn("Input file not found", proc_missing.stderr)

            proc_bad = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "cli.py"),
                    str(bad_json),
                    str(bad_json),
                    str(bad_json),
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn("Invalid JSON", proc_bad.stderr)


if __name__ == "__main__":
    unittest.main()
