"""Build the dense auxiliary annotations only from training and validation images."""
import base64
from collections import Counter
import hashlib
import io
import json
import random

from PIL import Image, ImageDraw

from public_pools import encode
from resume_data import preflight, read, record, ROOT, save, write
from scenes import DOMAINS, font, pixels, render


def extra(group):
    rng = random.Random(group)
    image = Image.new("RGB",(512,512),rng.choice(["#eeeaf1","#eff4ff","#f9f8f6","#202638"]))
    draw = ImageDraw.Draw(image)
    codes, boxes = [], []
    n = rng.randint(2,5)
    active = rng.randrange(n)
    for i,slot in enumerate(rng.sample(range(5),n)):
        code = str(rng.randint(0,10**rng.randint(1,6)-1))
        while code in codes:
            code = str(rng.randint(0,999999))
        codes.append(code)
        size = rng.randint(12,27)
        width = max(30,int(draw.textlength(code,font(size)))+rng.randint(10,32))
        height = size+rng.randint(6,23)
        x,y = rng.randint(10,500-width),slot*100+rng.randint(5,42)
        rect = x,y,x+width,y+height
        boxes.append(rect)
        bg = rng.choice(["#1559cc","#3165d4","#005bb4"]) if i == active else rng.choice(["#474741","#575754","#69384f","#285149"])
        draw.rounded_rectangle(rect,rng.randint(1,10),bg)
        draw.text((x+width/2,y+height/2),code,fill="white",font=font(size),anchor="mm")
    return image, codes, n, active, boxes


def examples(split,manifest):
    for domain in DOMAINS:
        path = f"datasets/processed/{domain}-{split}.jsonl"
        blob = (ROOT / path).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == manifest[path]
        for row in map(json.loads,blob.splitlines()):
            group = row["source_id"]
            assert group.startswith(f"v1/{domain}/{split}/")
            images, codes, n, active, boxes, _ = render(domain, group)
            image = images[-1]
            assert pixels(image)==row["frames_sha256"][-1]
            yield group,domain,image,codes,n,active,boxes
    for i in range(1200 if split=="train" else 120):
        group = f"regions-v1/{split}/{i}"
        yield group,"extra",*extra(group)


def build():
    preflight(500_000_000)
    folder = ROOT/"datasets/regions-v1"
    folder.mkdir(exist_ok=True)
    assert any("regions-v1" in r["revision"] and r["spdx"]=="MIT" for r in read("licenses.json"))
    manifest = read("datasets/hashes/manifest.json")["sha256"]
    seen = set()
    for path in manifest:
        if path.endswith("-test.jsonl"):
            for line in (ROOT/path).read_bytes().splitlines():
                r = json.loads(line)
                seen.update(r.get("frames_sha256",[]))
                if r.get("hash"):
                    seen.add(r["hash"])
    hashes, counts = {}, {}
    for split in ("train","validation"):
        data, stats = bytearray(), Counter()
        for group,domain,im,codes,n,active,boxes in examples(split,manifest):
            w,h = im.size
            resized = im.resize((512,512),Image.Resampling.LANCZOS)
            keys = {pixels(im),pixels(resized)}
            assert seen.isdisjoint(keys)
            seen.update(keys)
            b = io.BytesIO()
            resized.save(b,format="PNG",compress_level=2)
            targets = []
            for j,(l,t,r,bottom) in enumerate(boxes):
                assert 0<=l<r<w and 0<=t<bottom<h and 1<=len(codes[j])<=6 and codes[j].isdigit()
                targets.append([l/w,t/h,(r+1)/w,(bottom+1)/h,int(j==active),codes[j]])
            assert len(targets)==n and sum(t[4] for t in targets)==1
            data.extend(encode([domain,base64.b64encode(b.getvalue()).decode(),targets]))
            stats[domain]+=1
            stats["regions"]+=n
        assert data.count(b"\n")== (5200 if split=="train" else 360)
        name = f"regions-{split}.jsonl"
        save(folder/name,data)
        hashes[name]=hashlib.sha256(data).hexdigest()
        counts[split]=stats
        print(split,len(data),stats,flush=True)
    for name in ("NOTICE","LICENSE","licenses.json"):
        save(folder/name,(ROOT/name).read_bytes())
    write(folder/"regions.json",hashes)
    write(folder/"dataset-metadata.json",dict(title="Veldiq Regions V1",
        id="lucasvandeweerd/veldiq-regions-v1",licenses=[dict(name="other")],
        description="Original procedural training and validation images and annotations. MIT. See LICENSE and NOTICE."))
    assert {x.name for x in folder.iterdir()}==set(hashes)|{"NOTICE","LICENSE","licenses.json","regions.json","dataset-metadata.json"}
    p=read("state/progress.json")
    p["data"]["regions"]=counts
    record(p,["datasets/regions-v1/regions.json"])
    print(p["artifacts"]["datasets/regions-v1/regions.json"])


if __name__=="__main__":
    build()
