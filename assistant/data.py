"""Loads the read-only sample data and owns the one piece of mutable state: enrollments.

Seed files in data/ are never written. Enrollments are stored in a separate state
directory so tests and demos can start from a clean copy (see reset()).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from assistant import config


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text())


@dataclass
class DataStore:
    data_dir: Path = config.DATA_DIR
    state_dir: Path = config.STATE_DIR
    employees: dict[str, dict] = field(init=False)
    skills: dict[str, dict] = field(init=False)
    courses: dict[str, dict] = field(init=False)
    jobs: dict[str, dict] = field(init=False)

    def __post_init__(self) -> None:
        self.employees = {e["id"]: e for e in _load(self.data_dir / "employees.json")}
        self.skills = {s["id"]: s for s in _load(self.data_dir / "skills.json")}
        self.courses = {c["id"]: c for c in _load(self.data_dir / "courses.json")}
        self.jobs = {j["id"]: j for j in _load(self.data_dir / "jobs.json")}
        self.state_dir.mkdir(parents=True, exist_ok=True)

    # --- enrollments (mutable state) -------------------------------------------

    @property
    def _enrollments_file(self) -> Path:
        return self.state_dir / "enrollments.json"

    def enrollments(self) -> list[dict]:
        if not self._enrollments_file.exists():
            return []
        return _load(self._enrollments_file)

    def enrolled_course_ids(self, employee_id: str) -> set[str]:
        return {e["course_id"] for e in self.enrollments() if e["employee_id"] == employee_id}

    def add_enrollment(self, record: dict) -> None:
        records = [*self.enrollments(), record]
        self._enrollments_file.write_text(json.dumps(records, indent=2))

    # --- feedback (thumbs up/down per recommended item; collected, not used yet) ---

    @property
    def _feedback_file(self) -> Path:
        return self.state_dir / "feedback.jsonl"

    def add_feedback(self, record: dict) -> None:
        with self._feedback_file.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def feedback(self) -> list[dict]:
        if not self._feedback_file.exists():
            return []
        return [json.loads(line) for line in self._feedback_file.read_text().splitlines()]

    def reset(self) -> None:
        """Back to the seed state: forget every enrollment and feedback entry."""
        for f in self.state_dir.glob("*"):
            f.unlink()

    # --- small helpers ---------------------------------------------------------

    def skill_name(self, skill_id: str) -> str:
        return self.skills[skill_id]["name"] if skill_id in self.skills else skill_id
