"""Advance the private 0.5B experiment only across verified transitions."""
import fcntl
import time

from collect_student import collect, incident
from resume_data import preflight, read, ROOT
from submit_student import submit
from compare_validation import compare
from report_scores import report
from matched import matched
from score_choice_study import run as score_choice


def advance_corrected(p):
    student=p["student_v2"]
    if student["overfit"]=="PENDING":
        submit("v2-sanity-05b",True)
    elif student["overfit"]!="PASS":
        return False
    elif student["training"]=="PENDING":
        submit("v2-start-05b",True)
    elif student["training"]=="PAUSED" and student["last_training"].startswith("lucasvandeweerd/veldiq-v2-start-05b/"):
        submit("v2-train-05b",True)
    elif student["training"]=="COMPLETE" and student["resume"]=="PASS" and "route" not in student:
        submit("v2-route-05b",True)
    elif student.get("route")=="COMPLETE" and student["training"]=="COMPLETE" and student["resume"]=="PASS":
        return advance_scores(p,"v2")
    else:
        return False
    return True


def advance_scores(p,version):
    from review_v2 import evaluate,evaluate_comparisons
    student=p["student_"+version]
    assert student["training"]=="COMPLETE" and student["resume"]=="PASS" and student["route"]=="COMPLETE"
    if version=="v3" and student.get("fields")!="COMPLETE":
        return False
    if version in ("v2","v3"):
        for split in ("validation","calibration","test"):
            key="joined_"+split
            if key not in student:
                submit(f"{version}-joined-{split}-05b",True)
                return True
            if student[key]!="COMPLETE":
                return False
            if version+"_"+split not in p["metrics"]["quality"]:
                evaluate(split,version)
                p=read("state/progress.json")
            review=p["metrics"]["quality"][version+"_"+split]
            assert review["ref"]==student[key+"_ref"]
            if split=="validation" and review["regressions"]:
                return False
        if version+"_baseline_losses" not in p["metrics"]["quality"]:
            evaluate_comparisons(version)
    return False


def advance():
    preflight(200_000_000)
    p = read("state/progress.json")
    assert p["phase"] == 2 and p["gates"][:2] == ["PASS","PASS"]
    if p["active_kaggle_runs"]:
        collect()
        p = read("state/progress.json")
    if p["active_kaggle_runs"]:
        return True
    if "student_v3" in p:
        return advance_scores(p,"v3")
    student = p["student"]
    if student["overfit"] != "PASS":
        return False
    if student["training"] == "PENDING":
        submit("start-05b",True)
    elif student["training"] == "PAUSED" and student["last_training"].startswith("lucasvandeweerd/veldiq-start-05b/"):
        submit("train-05b",True)
    elif student["training"]=="COMPLETE" and student["resume"]=="PASS":
        sequence=[("calibration","calibration-05b"),("regions","regions-05b"),
                  ("binding","binding-05b"),("joined_validation","joined-validation-05b"),
                  ("joined_calibration","joined-calibration-05b"),("joined_test","joined-test-05b"),
                  ("0.8B","openjev-08b"),("text","text-05b"),
                  ("text_calibration","text-calibration-05b"),("text_test","text-test-05b"),
                  ("2B","openjev-2b")]
        for key,recipe in sequence:
            if key not in student:
                submit(recipe,True)
                return True
            if student[key]!="COMPLETE":
                return False
            if key=="joined_validation":
                review=p["metrics"].get("validation_review") or compare()
                if review["regressed_or_at_chance"]:
                    return False
            if key in ("joined_calibration","joined_test","0.8B","2B"):
                path=f"evals/{key}-metrics.json"
                if path not in p["artifacts"]:
                    report(key)
                if key=="joined_test" and "evals/choice-study-metrics.json" not in p["artifacts"]:
                    score_choice()
                if key in ("0.8B","2B") and f"evals/matched-{key}-metrics.json" not in p["artifacts"]:
                    matched(key)
        return advance_corrected(read("state/progress.json"))
    else:
        return False
    return True


if __name__ == "__main__":
    preflight()
    with (ROOT / "state/student.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(960):
            try:
                if not advance():
                    break
            except Exception as exc:
                incident(str(read("state/progress.json")["active_kaggle_runs"]),
                         f"Student watcher stopped ({type(exc).__name__}). Check ledger and status.")
                raise
            time.sleep(90)
