"""Weighted-score edge cases against independent Decimal, only synthetic numbers."""
from decimal import Decimal, localcontext
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile

root=pathlib.Path(__file__).resolve().parents[1]
runtime=pathlib.Path(sys.argv[1]).resolve()
q=lambda x:json.dumps(x,ensure_ascii=False,allow_nan=False)
tiny=math.ulp(0.0)
hi=float.fromhex("0x1.fffffffffffffp1023")
cases=[
    ([1e308,-1e308,1e-100],[1.,1.,1.]),
    ([1e308,0.],[tiny,1e308]),
    ([hi,-hi,tiny],[1.,1.,1.]),
    ([hi,-hi,tiny,tiny,tiny,tiny],[1.]*6),
    ([hi,-hi,1e-200],[hi,hi,hi]),
    ([-hi,hi,-1e-200],[hi,hi,hi]),
    ([hi,0.],[tiny,hi]),
    ([-hi,0.],[tiny,hi]),
    ([tiny,tiny],[hi,hi]),
    ([tiny,0.],[1.,1.]),
    ([hi,-hi,0.],[hi,hi,tiny]),
    ([hi,0.,hi],[tiny,hi,tiny]),
    ([hi]*64,[hi]*64),
    ([-hi]*64,[hi]*64),
    ([hi,-hi,1e-300],[tiny,tiny,tiny]),
    ([3.,9.,15.],[2.,3.,4.]),
]
rng=random.Random(70102)
for _ in range(120):
    high=math.ldexp(rng.uniform(.5,1.),rng.randint(850,1023))
    small=math.ldexp(rng.uniform(.5,1.),rng.randint(-1073,-500))
    weight=math.ldexp(rng.uniform(.5,1.),rng.randint(-1073,1023))
    values=[high,-high,small] if rng.randrange(2) else [-high,high,-small]
    cases.append((values,[weight]*3))
for _ in range(70):
    high=math.ldexp(rng.uniform(.5,1.),rng.randint(850,1023))
    w1=math.ldexp(rng.uniform(.5,1.),rng.randint(-1073,-900))
    w2=math.ldexp(rng.uniform(.5,1.),rng.randint(900,1023))
    cases.append(([high,0.,-high],[w1,w2,w1] if rng.randrange(2) else [w1,w2,0.]))
def oracle(values,weights):
    with localcontext() as c:
        c.prec=2400
        numerator=sum((Decimal.from_float(v)*Decimal.from_float(w) for v,w in zip(values,weights)),Decimal(0))
        denominator=sum((Decimal.from_float(w) for w in weights),Decimal(0))
        return float(numerator/denominator)
script=[f'取り込む {q(str(root/"hajimu_onnx.hjp"))} として P']
for i,(v,w) in enumerate(cases):
    want=oracle(v,w)
    script.append(f'変数 got_{i}=P["blend_scores"]({q([[[x]] for x in v])},{q(w)})[0][0]')
    if want==0 or abs(want)<1e-307:
        if i<16 or want==0:
            script.append(f'表示(got_{i}=={q(want)})')
        else:
            script.append(f'表示(abs(got_{i}-{q(want)})<={q(math.ulp(want))})')
    else:
        script.append(f'表示(abs(got_{i}/{q(want)}-1)<5e-14)')
with tempfile.TemporaryDirectory() as td:
    path=pathlib.Path(td)/"test.jp"
    path.write_text("\n".join(script)+"\n",encoding="utf-8")
    result=subprocess.run([runtime,path],cwd=td,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,(result.stdout,result.stderr)
    lines=result.stdout.splitlines()
    bad=[(i,lines[i],cases[i],oracle(*cases[i])) for i in range(len(lines)) if lines[i]!="真"]
    assert len(lines)==len(cases) and not bad,(len(lines),len(cases),bad[:4],result.stderr)
print(f"PASS {len(cases)} weighted score range/cancellation checks vs independent Decimal oracle")
