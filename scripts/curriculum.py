"""Join screened teacher scores to training groups and balance loss mass by cell."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

from public_pools import LOCALES, encode
from scenes import DOMAINS
from storage import ROOT, save

base = ROOT / "datasets"
rng = random.Random(87911)


def load(path):
    return map(json.loads, (base / path).read_bytes().splitlines())


def pool(name):
    return list(load(f"processed/{name}-train.jsonl"))


def supplements():
    intents = json.loads((base / "processed/intents.json").read_text())
    general = []
    by_lang = defaultdict(list)
    for r in pool("massive"):
        by_lang[r["lang"]].append(r)
    for lang in LOCALES:
        for r in rng.sample(by_lang[lang[:2]], 300 if lang == "en-US" else 30):
            r["options"] = intents.copy()
            general.append(r)
    by_label = defaultdict(list)
    for r in pool("imet"):
        by_label[r["target"]].append(r)
    for rows in by_label.values():
        rng.shuffle(rows)
    while len(general) < 1000:
        for rows in by_label.values():
            if rows and len(general) < 1000:
                general.append(rows.pop())
    robot = pool("roboarm")
    records = general + pool("routes-gui") + pool("routes-documents") + robot
    records += rng.sample(pool("routes-streams"), 1000-len(robot))
    assert Counter(r["domain"] for r in records) == dict.fromkeys(DOMAINS, 1000)
    for r in records:
        q = {k: r[k] for k in ("primitive", "question", "options", "target") if k in r}
        if "options" in q:
            rng.shuffle(q["options"])
        frames = [r["hash"]] if r["source_id"].startswith("imet/") else r.get("frames_sha256", [])
        yield dict(source_id=r["source_id"], domain=r["domain"], lang=r["lang"],
                   state="" if frames else r["state"], frames_sha256=frames, questions=[q])


def groups():
    pilot = {(r["id"], r["primitive"]): r for r in load("teacher/pilot1/accepted.jsonl")}
    assert len(pilot) == 173
    for domain in DOMAINS:
        for r in pool(domain):
            assert f"/{domain}/train/" in r["source_id"]
            for q in r["questions"]:
                s = pilot.pop((r["source_id"], q["primitive"]), None)
                if s:
                    assert s["options"] == q.get("levels", q.get("options", ["no", "yes"]))
                    q["teacher"] = s["probabilities"]
            r["questions"].append(r.pop("auxiliary"))
            r["state"] = ""
            yield r
    assert not pilot
    yield from supplements()


def attacked():
    scores = {(r["id"], r["task"]): r for r in load("teacher/challenge1/accepted.jsonl")}
    for row in load("teacher/challenge/challenge.jsonl"):
        row.pop("images")
        negative, point, _, _ = row["questions"]
        for q in row["questions"]:
            r = scores.pop((row["source_id"], q["task"]), None)
            if r:
                assert r["options"] == q.get("options", ["no", "yes"])
                q["teacher"] = r["probabilities"]
        row["questions"].extend([
            dict(primitive="box", question="Locate the blue code in the final image.", target=point.pop("box")),
            dict(primitive="box", question="Locate " + negative["question"].split()[3] + ".", target=None)])
        yield row
    assert not scores


def cell(row, q):
    return row["domain"], q["primitive"], q.get("lang", row["lang"])


def verify(records):
    counts, weights = Counter(), Counter()
    sources = Counter()
    for r in records:
        sources[r["source_id"].split("/")[0]] += 1
        for q in r["questions"]:
            counts[cell(r,q)] += 1
            if q["primitive"] == "choice":
                opts = q["options"]
                assert 1 <= len(opts) == len(set(opts)) <= 255 and q["target"] in opts
                alt = rng.sample(opts, len(opts))
                q["permutation"] = alt if alt != opts else opts[::-1]
            if "teacher" in q:
                assert abs(sum(q["teacher"])-1) < 1e-5
                assert len(q["teacher"]) == len(q.get("options", q.get("levels", [0,1])))
    assert len(counts) == 4*4*11
    total = sum(counts.values())
    for r in records:
        for q in r["questions"]:
            bucket = cell(r,q)
            mass = (0.50 if bucket[-1] == "en" else 0.05)/16
            q["weight"] = total*mass/counts[bucket]
            weights[bucket] += q["weight"]/total
    for domain in DOMAINS:
        for p in ("choice","noul","score","box"):
            for lang in LOCALES:
                assert abs(weights[domain,p,lang[:2]]-(0.5 if lang=="en-US" else 0.05)/16) < 1e-12
    return dict(groups=len(records), questions=total, sources=sources,
                teacher=sum("teacher" in q for r in records for q in r["questions"]),
                cells={"/".join(k): dict(n=v, mass=weights[k]) for k,v in sorted(counts.items())})


def build():
    manifest = json.loads((base / "hashes/manifest.json").read_text())
    assert manifest["split_hash_overlap"] == manifest["split_group_overlap"] == 0
    for path, digest in manifest["sha256"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest
    images = json.loads((base / "hashes/media.json").read_text())
    assert images["cross_split_rgb_overlap"] == 0
    available = set()
    for shard, info in images["train"].items():
        data = (base / "media" / shard).read_bytes()
        assert sha256(data).hexdigest() == info["sha256"]
        for line in data.splitlines():
            available.add(json.loads(line)[0])
        del data
    records = list(groups()) + list(attacked())
    assert len(records) == 8160
    assert all(set(r["frames_sha256"]) <= available for r in records)
    for r in records:
        r["reference_frame"] = len(r["frames_sha256"])-1 if r["frames_sha256"] else None
    rng.shuffle(records)
    report = verify(records)
    assert report["questions"] == 24960
    raw = b"".join(map(encode,records))
    report["sha256"] = sha256(raw).hexdigest()
    save(base / "processed/curriculum.jsonl", raw)
    save(base / "hashes/curriculum.json", encode(report))
    print({k:v for k,v in report.items() if k != "cells"})


if __name__ == "__main__":
    build()
