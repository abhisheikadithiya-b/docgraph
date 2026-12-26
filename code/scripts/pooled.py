import importlib, json, random, sys
sys.path.insert(0, ".")
sys.path.insert(0, ".official")
m = importlib.import_module("09_official_eval")
m.ensure_official()
gold, by_uid, by_text, order = m.load_gold(".official/tatqa_dataset_dev.json")

def rows(path):
    s = json.load(open(path))["samples"]
    r, _ = m.run_metric(gold, m.predictions(s, by_uid, by_text, order))
    return [x["em"] for x in r]

P = "results/phaseB/"
base = [rows(P + f"{j}/eval_dev.json") for j in ("j09_base_flat_s0", "j10_base_flat_s1", "j11_base_flat_s2")]
dg   = [rows(P + f"{j}/eval_dev.json") for j in ("j06_dg_flat_s0", "j07_dg_flat_s1", "j08_dg_flat_s2")]
n = len(base[0])
d = [sum(dg[s][q] - base[s][q] for s in range(3)) / 3 for q in range(n)]
print("POOLED mean dEM: %+.2f pp" % (100 * sum(d) / n))
rng = random.Random(0)
bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
print("95%% CI [%+.2f, %+.2f]" % (100 * bs[250], 100 * bs[9749]))
