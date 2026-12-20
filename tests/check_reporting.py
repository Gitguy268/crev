"""Exercise aggregate reporting on actual calibration predictions from the first fit."""
from resume_data import read
from report_scores import collect_cases,check_rows,score_rows

p=read("state/progress.json")
cases=collect_cases(p,"calibration")
assert len(cases)==1964
check_rows(cases,"calibration",False)
rows=[r for group in cases.values() for r in group]
truth=read("evals/first_fit.json")
for label,params in [("raw",{}),("fitted",truth["temperatures"])]:
    result=score_rows(rows,params)
    assert not result["drops"]
    for k,data in truth["calibration_fit_only"].items():
        name=("domain/" if "/" in k else "all/")+k
        actual=result["metrics"][name]
        for field,v in data[label].items():
            assert v==actual[field],(name,field)
print("Reconciled all first-fit calibration diagnostics by domain and primitive.")
