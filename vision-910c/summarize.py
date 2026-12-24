import hashlib,json,math
from collections import Counter
from pathlib import Path
from statistics import mean,median
z=Path(__file__).resolve().parent
def records(file):
    # Worker writes can interleave the newline separating two complete JSON records.
    raw=(z/file).read_text(encoding="utf8")
    stream=json.JSONDecoder()
    offset=0
    out=[]
    while offset<len(raw):
        if raw[offset].isspace():
            offset+=1
            continue
        row,offset=stream.raw_decode(raw,offset)
        out.append(row)
    return out
def p95(t):return sorted(t)[math.ceil(len(t)*.95)-1]
def rate(a,b):return f"{100*(1-a/b):.1f}%"
def order():
    sg,vl=[records(f"{engine}.order") for engine in ("sglang","vllm")]
    assert len(sg)==len(vl)==62
    for a,b in zip(sg,vl):
        assert a["digest"]==b["digest"] and a["expected"]==b["expected"]
        for v in [a,b]:
            assert not v["reasoning"] and not (v["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    print("order: prompt lengths match",sum(a["usage"]["prompt_tokens"]==b["usage"]["prompt_tokens"] for a,b in zip(sg,vl)))
    table=["| Three-image sequence | SGLang | vLLM Ascend | Both wrong |","|---|---:|---:|---:|"]
    for key,label in [("574","574 × 424, solid colors"),("573","573 × 424, solid colors"),("photo","Cat and dog photographs")]:
        pairs=[(a,b) for a,b in zip(sg,vl) if a["tag"]==key]
        both=sum(not a["ok"] and not b["ok"] for a,b in pairs)
        counts=[sum(p[i]["ok"] for p in pairs) for i in (0,1)]
        table.append(f"| {label} | {counts[0]}/{len(pairs)} | {counts[1]}/{len(pairs)} | {both} |")
        print(label,Counter((a["ok"],b["ok"]) for a,b in pairs))
    return "\n".join(table)
def times():
    sg,vl=[sorted(records(f"{engine}.tt"),key=lambda v:(v["stage"],v["case"],v["index"])) for engine in ("sglang","vllm")]
    assert len(sg)==len(vl)==104
    for rows in (sg,vl):
        assert len({(r["stage"],r["case"],r["index"]) for r in rows})==104
    for a,b in zip(sg,vl):
        assert a["digest"]==b["digest"] and a["rank"]==b["rank"]
        for v in (a,b):
            assert "error" not in v and v["done"] and v["usage"]["completion_tokens"]==1 and v["ttft"]>0
            assert not (v["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    print("ttft: prompt lengths match",sum(a["usage"]["prompt_tokens"]==b["usage"]["prompt_tokens"] for a,b in zip(sg,vl)))
    table=["| Input | Prompt tokens (SG / vLLM) | SGLang P50 | vLLM Ascend P50 | SGLang P95 | vLLM Ascend P95 |","|---|---:|---:|---:|---:|---:|"]
    for k,label in [("text","Text control"),("cat","Cat"),("medium","896 × 672"),("large","2400 × 1700"),("pair","Two large images"),("triple","Three images"),("burst","Three images, concurrency 8")]:
        arms=[[r for r in d if (r["case"] if r["stage"]=="serial" else "burst")==k] for d in (sg,vl)]
        lens=[sorted({r["usage"]["prompt_tokens"] for r in d}) for d in arms]
        assert all(len(ls)==1 for ls in lens)
        vals=[[r["ttft"] for r in d] for d in arms]
        assert len(vals[0])==len(vals[1])==(32 if k=="burst" else 12)
        table.append(f"| {label} | {lens[0][0]} / {lens[1][0]} | "+" | ".join(f"{fn(t):.1f}" for fn in (median,p95) for t in vals)+" |")
        print(k,[round(median(t[8:]),1) for t in vals],[Counter(r['token'] for r in d) for d in arms])
    return "\n".join(table)
def vision():
    group=[json.loads((z/(name+".json")).read_text()) for name in ("base","fused","graph","vl")]
    table=["| JPEG input | Native blocks | Fused eager | Fusion + graph cache | vLLM Ascend eager | Eager reduction vs vLLM |","|---|---:|---:|---:|---:|---:|"]
    for k,label in zip(["cat","dog","medium","large","two","pair","triple"],["Cat","Dog","896 × 672","2400 × 1700","Cat + dog","Two large images","Three images"]):
        rows=[g[k] for g in group]
        assert all(r["bytes"]==rows[0]["bytes"] and r["rows"]==rows[0]["rows"] and len(r["times"])==32 for r in rows)
        assert all(r["digest"]==rows[0]["digest"] for r in rows[1:3])
        ts=[median(t[-1] for t in r["times"][8:]) for r in rows]
        print(k,rows[-1].get("cosine"),rows[-1].get("exact"))
        table.append("| "+label+" | "+" | ".join(f"{t:.2f}" for t in ts)+" | "+rate(ts[1],ts[3])+" |")
    return "\n".join(table)
for fn,f in [(order,"vllm.order"),(times,"vllm.tt"),(vision,"vl.json")]:
    if (z/f).exists():
        result=fn()
        (z/(fn.__name__+".md")).write_text(result+"\n",encoding="utf8",newline="\n")
        print(result)
