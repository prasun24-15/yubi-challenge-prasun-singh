"""SUBMISSION.md must follow the assignment template and the 800-word limit."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "Submission Header", "Candidate Name", "Institution & Roll Identifier", "GitHub Repository Link",
    "Target Commit Hash", "1. Problem Definition", "2. Solution Approach", "3. User Interface Design",
    "4. System Architecture & Technical Approach", "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics", "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
]


def test_submission_template_and_word_limit():
    text = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    for h in REQUIRED:
        assert h in text, h
    words = len(re.findall(r"\S+", text))  # strict: every whitespace-separated token counts
    assert words <= 800, f"{words} words"
    assert "Prasun Singh" in text and "23BRS1117" in text and "VIT Chennai" in text
