"""Regenerate the paper comparisons from the recorded GPU measurements on a CPU."""
import csv
import json
import math
import sys
from itertools import product, pairwise
from pathlib import Path
from statistics import geometric_mean as geo, median
from time import perf_counter

from selector import model
from selector.evaluate import evaluate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/graph_default"
OUT = ROOT / "analysis"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def export(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(t, best):
    r = [a/b for a,b in zip(t, best)]
    return dict(n=len(t), exact=r.count(1), within5=sum(x<=1.05 for x in r),
                geomean=geo(r), worst=max(r), above20=sum(x>1.2 for x in r),
                total_ratio=sum(t)/sum(best))


def width_rule(train, kind):
    """Best two-leaf rule on the source development data; each leaf can use any route."""
    widths = sorted({e["shape"]["C"] for e in train})
    def score(rule):
        c, small, large = rule
        return sum(math.log(e["measured_ms"].get(
            small if e["shape"]["C"]<=c else large, math.inf)/e["best_ms"]) for e in train)
    thresholds = [(a+b)/2 for a,b in pairwise(widths)]
    routes = model.ROUTES[kind]
    return min(product(thresholds, routes, routes), key=score)


def compare(records, params):
    dev = evaluate(records, params, ["cal_pool"])
    val = evaluate(records, params, ["val18","val_ext"])
    assert len(val)==69 and len(dev)==54
    raw = {(g,e["case"]["id"]):e["strategies_graph"] for g,data in records.items() for e in data}
    rules = {}
    for g,k in product(records,model.ROUTES):
        train = [x for x in dev if x["gpu"]!=g and x["kind"]==k]
        rules[g,k] = width_rule(train,k)
    print("Source width rules", rules)
    cases = []
    for x in val:
        g, k, s = x["gpu"], x["kind"], x["shape"]
        t, best = x["measured_ms"], x["best_ms"]
        hw = model.HW[g]
        threshold, left, right = rules[g,k]
        rule = left if s["C"]<=threshold else right
        if x["predicted_ms"][rule] is None:
            rule = "q4" if k=="attention" else "staged"
        base = raw[g,x["id"]]["baseline" if k=="attention" else "staged"]["ms"]
        fixed = "q3" if k=="attention" else "staged"
        out = dict(gpu=g, case=x["id"], kind=k, split=x["split"], **s,
                   winner="+".join(p for p in t if t[p]==best), best_ms=best,
                   graph_ms=base, fixed_ms=t[fixed], width_choice=rule, width_ms=t[rule],
                   bcm_choice=x["selected"], bcm_ms=x["selected_ms"],
                   regret=x["regret"], launches_tested=len(t), one_pass_ms=sum(t.values()))
        for name, profile, rates in [
            ("prior",hw,model.P0),
            ("no_dispatch",dict(hw,tau_dispatch=0),params[g]),
            ("peak_gemm",dict(hw,P_lib=hw["P"]),params[g]),
            ("no_cache_credit",dict(hw,l2=0),params[g])]:
            route = model.select(k,profile,s,rates)["selected"]
            out[name+"_ms"] = t[route]
        cases.append(out)
    export("validation",cases)
    stats = []
    for label,subset in [("all",cases)] + [(v,[x for x in cases if x[key]==v])
            for key in ("kind","gpu","split") for v in sorted({x[key] for x in cases})]:
        oracle = [x["best_ms"] for x in subset]
        for name in ("fixed","width","prior","no_dispatch","peak_gemm","no_cache_credit","bcm"):
            t = [x[name+"_ms"] for x in subset]
            stats.append(dict(scope=label,policy=name,**metrics(t,oracle)))
        for name in ("graph","fixed","width"):
            pairs = [(x[name+"_ms"],x["bcm_ms"]) for x in subset]
            print(label,name,"/ BCM",round(geo(a/b for a,b in pairs),5),
                  "W/T/L",sum(a>b for a,b in pairs),sum(a==b for a,b in pairs),sum(a<b for a,b in pairs))
    export("policies",stats)
    for e in stats[:7]:
        print(e["policy"],e["exact"],round(e["geomean"],5),round(e["worst"],3),
              e["above20"],round(e["total_ratio"],4))
    print("Oracle including graph",geo(x["bcm_ms"]/min(x["graph_ms"],x["best_ms"]) for x in cases))
    print("Graph strictly faster than all candidates",sum(x["graph_ms"]<x["best_ms"] for x in cases))
    print("Candidates timed",sum(e["launches_tested"] for e in cases),
          "sum of per-route median times (ms)",sum(e["one_pass_ms"] for e in cases))
    for k in model.ROUTES:
        for route in model.ROUTES[k]:
            usable = [e for e in val if e["kind"]==k and route in e["measured_ms"]]
            print("Fixed",route,metrics([e["measured_ms"][route] for e in usable],[e["best_ms"] for e in usable]))
    # A different fixed pair may be chosen retrospectively for each GPU.
    for g,k in product(records,model.ROUTES):
        sub = [e for e in val if e["gpu"]==g and e["kind"]==k]
        common = set.intersection(*(set(e["measured_ms"]) for e in sub))
        print("Best fixed",g,k,min(common,key=lambda r:geo(e["measured_ms"][r] for e in sub)))
    return val


def sweep(params):
    points = read(DATA/"l4/sublayer/l4_route_scan_23.json")["points"]
    rows, seen = [], set()
    for p in points:
        s = {field:p[field] for field in ("B","N","C","h","w")}
        key = tuple(s.values())
        if key in seen:
            continue
        seen.add(key)
        answer = model.select("attention","l4",s,params["l4"])
        m = {tag:v["graph_ms"] for tag in model.ROUTES["attention"]
             if (v:=p["variants"][tag+"/s0"])["status"]=="ok"}
        best = min(m.values())
        chosen = answer["selected"]
        info = dict(**s, best_ms=best, best=min(m,key=m.get), selected=chosen,
                    selected_ms=m[chosen], regret=m[chosen]/best)
        for r,t in answer["predicted"].items():
            info[r+"_ms"]=m.get(r)
            info[r+"_pred_ms"]=t*1000 if math.isfinite(t) else None
        rows.append(info)
    export("l4_sweep",rows)
    times=[e["best_ms"] for e in rows]
    for k in ("q2_ms","q4_ms","selected_ms"):
        print("Sweep",k,metrics([e[k] for e in rows],times))


def networks(params):
    rows=[]
    for g in params:
        plan=read(ROOT/f"plan_{g}.json")["models"]
        for f in sorted((DATA/g).glob("e2e_*/*.json")):
            t=read(f)
            assert t["plan"]==plan[t["program_key"]] and t["correctness"]["pass"]
            base=t["full_network"]["torch_ref"]["ms"]
            ours=t["full_network"]["selected"]["ms"]
            rows.append(dict(gpu=g,network=t.get("model","unet"),program=t["program_key"],
                             baseline_ms=base,selected_ms=ours,speedup=base/ours,
                             max_abs=t["correctness"]["max_abs"],rel_l2=t["correctness"]["rel_l2"]))
    export("networks",rows)
    for n in sorted({e["network"] for e in rows}):
        r=[e for e in rows if e["network"]==n]
        print(n,len(r),min(e["speedup"] for e in r),max(e["speedup"] for e in r),
              max(e["max_abs"] for e in r),max(e["rel_l2"] for e in r))


def cost(val,params):
    args=[(x["kind"],x["gpu"],x["shape"],params[x["gpu"]]) for x in val]
    def run():
        for a in args:
            model.select(*a)
    run()
    samples=[]
    for _ in range(31):
        start=perf_counter()
        run()
        samples.append((perf_counter()-start)*1e3)
    print("Python",sys.version.split()[0],"31 sweeps; median ms per 69, us per choice:",
          median(samples),median(samples)*1000/len(args))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    params=read(ROOT/"parameters.json")["params"]
    records={g:[json.loads(line) for line in (DATA/g/"selector"/f"selector_{g}.jsonl").read_text(
        encoding="utf8").splitlines()] for g in params}
    val=compare(records,params)
    sweep(params)
    networks(params)
    cost(val,params)
