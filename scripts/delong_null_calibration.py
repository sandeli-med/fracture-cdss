import sys, types, importlib.util, numpy as np
src_path = sys.argv[1]; R = int(sys.argv[2])
code = open(src_path).read()
def load(c, name):
    m = types.ModuleType(name); exec(compile(c, src_path, "exec"), m.__dict__); return m
mods = {"correct": load(code, "s_ok"),
        "mutant": load(code.replace("delongcov = sx / m + sy / n", "delongcov = sx / m"), "s_bad")}
assert "delongcov = sx / m + sy / n" in code
for name, mod in mods.items():
    rng = np.random.default_rng(22); zs = []; ps = []
    for _ in range(R):
        y = rng.binomial(1, 0.3, 200)
        a = np.clip(rng.normal(0.3 + 0.35*y, 0.25), 0, 1)
        b = np.clip(rng.normal(0.3 + 0.35*y, 0.25), 0, 1)
        r = mod.delong_roc_test(y, a, b)
        if r.get("z") is not None: zs.append(abs(r["z"])); ps.append(r["p_value"])
    print(f"{name}: n={len(zs)} mean|z|={np.mean(zs):.3f} FPR@0.05={100*np.mean(np.array(ps)<0.05):.1f}%")
