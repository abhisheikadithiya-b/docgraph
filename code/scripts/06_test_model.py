"""Step 5a smoke test. CPU is fine, no downloads. Run:  python 06_test_model.py   (or scripts/06_test_model.py)
Checks shapes, finite losses, that gradients reach every parameter, and prints parameter counts."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docgraph_model import *

torch.manual_seed(0)
ok = True
def check(name, cond):
    global ok
    ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name)

# 1) fourier
b = torch.rand(7, 4)
p = fourier_2d(b, 64)
check("fourier_2d shape [7,64]", p.shape == (7, 64))
check("fourier_2d differs for different boxes", (p[0] - p[1]).abs().sum() > 0)

# 2) scatter softmax
logit = torch.randn(10, 4); idx = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 3])
s = scatter_softmax(logit, idx, 5).detach()
sums = torch.zeros(5, 4).index_add_(0, idx, s)
check("scatter_softmax sums to 1 per node with edges", torch.allclose(sums[:4], torch.ones(4, 4), atol=1e-5))

# 3) small end-to-end model, two tables of different size
D_LM, C = 64, 32
model = EGPRE(D_LM, C, d_g=32, heads=4, layers=2, k_ctx=4, d_align=16)
n1, n2 = 6, 9
Ntot = n1 + n2
batch = torch.tensor([0] * n1 + [1] * n2)
boxes = torch.rand(Ntot, 4).sort(dim=-1)[0].clamp(0, 1)
src = torch.cat([torch.arange(0, n1 - 1), n1 + torch.arange(0, n2 - 1)])
dst = src + 1
edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
edge_type = torch.cat([torch.zeros(len(src)), torch.full((len(src),), 2.)]).long()
edge_type[0] = 4                                           # include one HEADER-SPAN edge
edge_attr = torch.randn(edge_index.size(1), 6)
text_emb = torch.randn(Ntot, D_LM) * 0.02
feat = torch.randn(2, C, 16, 16)

out = model(feat, boxes, text_emb, batch, edge_index, edge_type, edge_attr)
check("cell tokens z shape", out["z"].shape == (Ntot, D_LM))
check("context tokens shape", out["ctx"].shape == (2, 4, D_LM))
check("graph states shape", out["h"].shape == (Ntot, 32))
lt = model.topo_loss(out["h"], edge_index, edge_type, batch)
la = model.align_loss(out["u"], out["h"], batch)
check(f"topo loss finite ({lt.item():.3f})", torch.isfinite(lt))
check(f"align loss finite ({la.item():.3f})", torch.isfinite(la))
(out["z"].pow(2).mean() + out["ctx"].pow(2).mean() + lt + la).backward()
missing = [n for n, p_ in model.named_parameters() if p_.requires_grad and p_.grad is None]
check("gradients reach every parameter" + (f"  (missing: {missing})" if missing else ""), not missing)
parts = split_by_graph(out["z"], batch, 2)
check("split_by_graph sizes", [t.size(0) for t in parts] == [n1, n2])
check("output token scale is small (std < 0.1)", out["z"].std().item() < 0.1)

# 4) optional: real layout graph from Step 4
gp = "data/graphs/dev.jsonl"
if os.path.exists(gp):
    g = json.loads(open(gp).readline())
    N = len(g["node_cell_ids"]); ei = torch.tensor(g["edge_index"]); et = torch.tensor(g["edge_type"])
    ea = torch.tensor(g["edge_attr"])
    h = RGAT(D_LM, 32, 2, 4)(torch.randn(N, D_LM), torch.rand(N, 4), ei, et, ea)
    check(f"RGAT on a REAL graph ({N} nodes, {ei.size(1)} edges)", h.shape == (N, 32) and torch.isfinite(h).all())
else:
    print("skip  real-graph test (no data/graphs/dev.jsonl in this folder)")

# 5) parameter count at the REAL sizes (Qwen2.5-0.5B: 896, SigLIP-base: 768)
real = EGPRE(896, 768)
n_real = sum(p_.numel() for p_ in real.parameters())
print(f"\nEGPRE + RGAT trainable params at real sizes: {n_real/1e6:.1f} M   (paper draft claimed ~142 M including LoRA)")
real15 = EGPRE(1536, 768)
print(f"same for a 1.5B decoder (width 1536): {sum(p_.numel() for p_ in real15.parameters())/1e6:.1f} M")
print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
