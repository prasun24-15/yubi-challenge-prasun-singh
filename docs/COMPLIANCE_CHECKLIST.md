# Compliance Checklist — derived from "VIT X Yubi Assignment" PDF

Each row comes from the assignment PDF (page numbers in brackets). Status is
updated in the final audit (Stage H). Nothing here is invented: rows marked
*interpretation* say how an ambiguous requirement was read.

| # | Requirement (source) | How it is satisfied | Status |
|---|---|---|---|
| R1 | Select one problem; Problem 4 — "AI Voice Agent Safety & Invariant Verification": rigorous validation framework to continuously audit autonomous voice agents at 100,000 daily calls against policy violations and safety breaches [p1] | VoxWarden streaming auditor, `src/voxwarden` | PASS |
| R2 | Any tech stack; AI assistants permitted [p1] | Python 3.10 stdlib runtime; AI use logged in SUBMISSION §8 | PASS |
| R3 | Hard cutoff Sunday 5:00 PM IST; commits after it disqualify [p1] | Final SHA must be committed before 17:00 IST. Pushing is the candidate's action | PENDING: commit/push before 17:00 IST is the candidate's action |
| R4 | Submit to coordinator: full name + roll no., problem id & title, public GitHub URL, frozen commit SHA [p1–2] | Candidate action. Metadata in SUBMISSION header | PENDING: candidate submits to coordinator |
| R5 | Repo layout: `README.md`, `SUBMISSION.md`, `Dockerfile` (or pinned lockfile), `src/`, `tests/` [p2] | All present at repo root | PASS |
| R6 | README covers architectural execution flow + run commands [p2] | README.md | PASS |
| R7 | One command builds and runs end-to-end on sample evaluation data within 3 minutes [p2] | `python run.py` (no make/docker needed); `make run`, `docker build && docker run` also given. Measured wall time recorded | PASS (`python run.py` about 3–6 s; Docker run verified on Linux by GitHub Actions CI) |
| R8 | Strict dependency pinning; container init must not fail [p2] | Runtime has zero third-party deps; dev deps pinned `==` in `requirements-dev.txt`; base image tag pinned. *Dockerfile could not be built on the dev machine (Docker not installed)* | PASS for Python (stdlib runtime; hash-locked dev deps verified in clean venv); Docker build/run/tests verified on Linux by GitHub Actions CI (run 47586423848) |
| R9 | Automated tests demonstrating core system invariants [p2] | `tests/` — invariant, property-based (Hypothesis), unit, adversarial | PASS (161 tests, 12 invariants) |
| R10 | No hardcoded logic / lookup tables / overfitting; runs on out-of-sample data and stress workloads [p2] | Semantic detectors are learned; evaluated on held-out *template families* never seen in training; adversarial perturbation set; stress bench at 100k calls | PASS, with documented weak semantic recall/precision |
| R11 | Code freeze after 5 PM [p2] | Candidate action | PENDING: candidate action |
| R12 | SUBMISSION.md ≤ 800 words, exact template: header (problem, name, institution\|roll, repo URL, commit hash) + 8 sections [p3] | SUBMISSION.md; word count checked by `tests/test_submission_doc.py` | PASS (≤ 800 words, enforced by test) |
| R13 | §6 benchmarks must state environment parameters and baseline data assumptions [p3] | Bench writes `bench_out/benchmark.json` incl. host info; rendered to `docs/BENCHMARKS.md`; synthetic data labelled as such | PASS |
| R14 | §7 bottlenecks at 10× scale + remediation [p3] | SUBMISSION §7, ARCHITECTURE §12 | PASS |
| R15 | §8 list all AI tools; ≥1 genuine instance of flawed AI output with diagnosis + fix [p3] | Taken from `docs/DEVLOG.md` (genuine events only) | PASS (genuine events from DEVLOG) |
| R16 | Evaluation: correctness & invariants 35%, engineering rigor 25%, performance 20%, defense 20% [p4] | Design priorities follow these weights | n/a |

*Interpretation notes*
- The PDF gives no dataset for Problem 4. All data here is **synthetic**, made by
  `voxwarden.synth`. No real-world validation is claimed.
- "Sample evaluation data" (R7) is read as a generated sample of a few thousand
  calls with injected faults (duplicates, reordering, gaps). The full 100k-call
  workload is a separate benchmark command.
- The example invariant "zero double-fills for Problem 4" in the PDF names a
  trading concept (the PDF appears to re-use text from another problem list).
  The equivalent for an auditor is **exactly-once evaluation**: each call event
  is counted once, and each call has one current verdict no matter how often
  or in what order events arrive.
