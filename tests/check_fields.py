"""Check isolated v3 data, feature order, shapes and parameter limits without inference."""
import json
import torch
from train.fields import FieldHead,financial_input,financial_state,row_order,ACTIONS
from resume_data import ROOT,read,job_key,student_key
from submit_student import bundle

cfg=read("configs/v3-fields-05b.json")["config"]
assert job_key(cfg)=="fields" and student_key(cfg)=="student_v3"
with torch.device("meta"):
    model=FieldHead()
    assert model.action(model.strips(torch.empty(4,3,512,512),torch.empty(4))).shape==(4,4)
    assert sum(p.numel() for p in model.parameters())==cfg["parameters"]
    assert cfg["parameters"]+647330682<=650000000
assert row_order(dict(primitive="choice",options=ACTIONS[::-1],question="Highlighted item?"))==[3,2,1,0]
assert row_order(dict(primitive="choice",options=ACTIONS,question="Which file?")) is None
facts=financial_state("Star plc | EBITDA | £1.2m\nStar plc | revenue | £4,000,000\nStar plc (prior year) | revenue | £300m")
assert facts==[("star plc",0,1200000.,100000.),("star plc",1,4000000.,1.)]
assert financial_input(facts,"Star plc's EBITDA margin is 30%.")[22:]==[0.]*7+[1.,1.,0.]
assert financial_input(facts,"Other plc's EBITDA margin is 30%.")[14]==0
assert financial_input(facts,"It is raining.") is None
for split,n in [("train",33859),("validation",1973)]:
    path=ROOT/f"datasets/fields-fit-v3/financial-{split}.jsonl"
    with path.open() as f:
        assert sum(financial_input(financial_state(a),b) is not None for a,b,y in map(json.loads,f))==n
code=bundle(cfg,cfg["stop_s"])
assert code.index(b"nvidia-smi")<code.index(b"import torch") and b".generate(" not in code
assert b"fields_run(" in code and b"from train." not in code
print("Verified metadata, shapes and parsing without local model execution.")
