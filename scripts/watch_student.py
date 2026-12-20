"""Advance the private 0.5B experiment only across verified transitions."""
import fcntl
import time

from collect_student import collect, incident
from resume_data import preflight, read, ROOT
from submit_student import submit


def advance():
    preflight(200_000_000)
    p = read("state/progress.json")
    assert p["phase"] == 2 and p["gates"][:2] == ["PASS","PASS"]
    if p["active_kaggle_runs"]:
        collect()
        p = read("state/progress.json")
    if p["active_kaggle_runs"]:
        return True
    student = p["student"]
    if student["overfit"] != "PASS":
        return False
    if student["training"] == "PENDING":
        submit("start-05b",True)
    elif student["training"] == "PAUSED" and student["last_training"].startswith("lucasvandeweerd/veldiq-start-05b/"):
        submit("train-05b",True)
    else:
        return False
    return True


if __name__ == "__main__":
    preflight()
    with (ROOT / "state/student.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(120):
            try:
                if not advance():
                    break
            except Exception as exc:
                incident(str(read("state/progress.json")["active_kaggle_runs"]),
                         f"Student watcher stopped ({type(exc).__name__}). Check ledger and status.")
                raise
            time.sleep(120)
