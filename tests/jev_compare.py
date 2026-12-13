"""Compare two decision outputs (reference vs vkllm --decide [--decide-debug]): probability differences, top-1 agreement,
KL(reference || vkllm) and, when both have slot_logits, the raw head output difference.

  python tests/jev_compare.py ref.json vkllm.json [max_abs_prob_diff_limit]
"""
import json, math, sys

a = json.load(open(sys.argv[1], encoding="utf-8"))["results"]
b = json.load(open(sys.argv[2], encoding="utf-8"))["results"]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else None
assert len(a) == len(b), "different number of results"
worst, same, kls, zs = 0.0, 0, [], []
print("%-12s %-7s %-9s %-9s  %s" % ("id", "kind", "max|dp|", "KL", "ref -> vkllm"))
for x, y in zip(a, b):
    pa, pb = x["probabilities"], y["probabilities"]
    d = max(abs(u - v) for u, v in zip(pa, pb))
    kl = sum(u * math.log(max(u, 1e-12) / max(v, 1e-12)) for u, v in zip(pa, pb) if u > 0)
    worst = max(worst, d); kls.append(kl)
    top = max(range(len(pa)), key=pa.__getitem__) == max(range(len(pb)), key=pb.__getitem__)
    same += top
    if "slot_logits" in x and "slot_logits" in y:
        zs.append(max(abs(u - v) for u, v in zip(x["slot_logits"], y["slot_logits"])))
    print("%-12s %-7s %-9.4f %-9.5f  %s -> %s%s" % (str(x.get("id")), x["kind"], d, kl, [round(u, 3) for u in pa], [round(v, 3) for v in pb], "" if top else "  TOP-1 DIFFERS"))
print("\n%d decisions: top-1 agreement %d/%d, max |dp| %.4f, mean KL %.5f%s"
      % (len(a), same, len(a), worst, sum(kls) / len(kls), (", max raw slot diff %.3f" % max(zs)) if zs else ""))
if limit is not None and (worst > limit or same != len(a)):
    sys.exit("FAIL: outside the limit")
