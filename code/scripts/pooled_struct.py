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

A = "results/phaseA/"
a0 = "results/a0/eval/"
base = [rows(a0 + "j00e_base_lr2e4_s0/eval_dev.json"),
        rows(A + "j02_base_clean_s1.eval_dev.json"),
        rows(A + "j04_base_clean_s2.eval_dev.json")]
dg   = [rows(a0 + "j00f_dg_lr2e4_s0/eval_dev.json"),
        rows(A + "j01_dg_clean_s1.eval_dev.json"),
        rows(A + "j05_dg_clean_s2.eval_dev.json")]
n = len(base[0])
d = [sum(dg[s][q] - base[s][q] for s in range(3)) / 3 for q in range(n)]
print("POOLED structured mean dEM: %+.2f pp" % (100 * sum(d) / n))
rng = random.Random(0)
bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
print("95%% CI [%+.2f, %+.2f]" % (100 * bs[250], 100 * bs[9749]))
