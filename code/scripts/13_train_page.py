"""Phase E: TAT-DQA page-level trainer (baseline and DocGraph-VLM).

Both models get the exact same page content (from 12_parse_tatdqa.py), question,
prompt head/tail, targets (including CALC targets), epochs, batch size and LR.
  --model baseline : text-only LoRA on Qwen2.5-0.5B-Instruct
  --model docgraph : same LM + frozen SigLIP page image + cell/paragraph layout
                     graph + EGPRE/RGAT (same parts as 07_train_docgraph.py)

Data (written by 12_parse_tatdqa.py):
  --data_root data/tatdqa
    rendered/{split}/<uid>.{json,png}   graphs/{split}.jsonl       (clean)
    rendered_ocr/{split}/<uid>.{json,png} graphs_ocr/{split}.jsonl (--ocr)
  --ocr selects the real-Tesseract OCR cache.

Smoke test (2 docs, 1 epoch, both models):
  python scripts/13_train_page.py --model docgraph --max_train 2 --max_eval 2 \
      --epochs 1 --log_every 1 --no_grad_ckpt --out /kaggle/working/out/smoke_dg
"""
import argparse, glob, json, math, os, random, re, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tatqa_utils import make_train_target, finalize_prediction
from docgraph_model import EGPRE, FrozenSigLIP

HEAD = ("Answer the question using the table and text. Give the answer; "
        "after '|' give the scale if there is one.\n")
PAGE_PREFIX = "Page:\n"


# ---------------------------------------------------------------- data
def ans_to_text(ans, scale):
    a = " ; ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
    return a + (f" | {scale}" if scale else "")


def sub_dirs(ocr):
    return ("rendered_ocr", "graphs_ocr") if ocr else ("rendered", "graphs")


def load_metas(data_root, split, ocr=False):
    metas = {}
    for f in sorted(glob.glob(os.path.join(data_root, sub_dirs(ocr)[0], split, "*.json"))):
        with open(f) as fh:
            m = json.load(fh)
        metas[m["uid"]] = m
    return metas


def load_graphs(data_root, split, ocr=False):
    graphs = {}
    path = os.path.join(data_root, sub_dirs(ocr)[1], f"{split}.jsonl")
    if not os.path.isfile(path):
        sys.exit(f"ERROR: {path} missing. Run 12_parse_tatdqa.py --split {split}"
                 + (" --ocr" if ocr else "") + " first.")
    with open(path) as fh:
        for line in fh:
            if line.strip():
                g = json.loads(line)
                graphs[g["uid"]] = g
    return graphs


def load_examples(metas, graphs, max_docs=0, train_mode=False, calc=True):
    uids = [u for u in sorted(metas) if u in graphs]
    if max_docs:
        uids = uids[:max_docs]
    out = []
    for uid in uids:
        m = metas[uid]
        for q in m.get("questions", []):
            gold = ans_to_text(q["answer"], q.get("scale"))
            target = gold
            if calc and q.get("answer_type") == "arithmetic":
                t = make_train_target(q)
                if t is None and train_mode:
                    continue                     # unverifiable derivation: skip for training only
                if t is not None:
                    target = t
            out.append(dict(uid=uid, qid=q["uid"], question=q["question"],
                            target=target, gold=gold, type=q["answer_type"]))
    return out


def build_page_cache(meta, graph, tok, max_ctx, max_cell_tokens):
    """Tokenize the page context once (PAGE_PREFIX + meta['text']), keeping a
    node index per token and the literal separators between node spans."""
    text = meta["text"]
    nodes = meta["nodes"]
    if [n["id"] for n in nodes] != list(range(len(nodes))):
        sys.exit(f"ERROR: node ids are not 0..N-1 for {meta['uid']}")
    full = PAGE_PREFIX + text
    enc = tok(full, add_special_tokens=False, truncation=True,
              max_length=max_ctx, return_offsets_mapping=True)
    ctx_ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    shift = len(PAGE_PREFIX)
    spans = [(n["span"][0] + shift, n["span"][1] + shift) for n in nodes]

    node_map = []
    for s, e in offsets:
        best_n, best_ov = -1, 0
        if e > s:
            for i, (ns, ne) in enumerate(spans):
                ov = min(e, ne) - max(s, ns)
                if ov > best_ov:
                    best_n, best_ov = i, ov
        node_map.append(best_n)

    cell_text_ids = []
    for n in nodes:
        ids = tok(n["text"], add_special_tokens=False, truncation=True,
                  max_length=max_cell_tokens).input_ids
        cell_text_ids.append(ids)

    # one-token-per-node layout for --cell_mode replace, with the literal
    # separators (" | " and "\n") untouched between node spans
    chunks = []
    for i, n in enumerate(nodes):
        chunks.append(("node", [], i))
        if i + 1 < len(nodes):
            gap = text[n["span"][1]:nodes[i + 1]["span"][0]]
            if gap:
                gids = tok(gap, add_special_tokens=False).input_ids
                if gids:
                    chunks.append(("sep", gids, -1))

    return {
        "ctx_ids": ctx_ids,
        "node_map": node_map,
        "cell_text_ids": cell_text_ids,
        "n_nodes": len(nodes),
        "boxes": [n["box"] for n in nodes],
        "edge_index": graph["edge_index"],
        "edge_type": graph["edge_type"],
        "edge_attr": graph["edge_attr"],
        "replace_chunks": chunks,
    }


# ---------------------------------------------------------------- metrics
def _norm(s):
    s = re.sub(r"[\$,%]", "", s.lower().strip())
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" \"'").rstrip(" .;:")
    try:
        return str(round(float(s), 2))
    except ValueError:
        return s


def parse_answer(text):
    a, _, sc = text.partition("|")
    items = sorted(_norm(x) for x in a.split(";") if x.strip())
    return items, _norm(sc)


def score(pred, gold):
    (pi, ps), (gi, gs) = parse_answer(pred), parse_answer(gold)
    em = float(pi == gi and ps == gs)
    pt, gt = " ".join(pi).split(), " ".join(gi).split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        f1 = 0.0
    else:
        p, r = common / len(pt), common / len(gt)
        f1 = 2 * p * r / (p + r)
    return em, f1


def save_eval(a, evald, raw_preds, preds):
    by = defaultdict(list)
    for e, p in zip(evald, preds):
        by[e["type"]].append(score(p, e["gold"]))
        by["ALL"].append(score(p, e["gold"]))
    print(f"\n=== TAT-DQA 13_train_page ({a.model}, ocr={a.ocr}) | eval on {a.eval_split} ===")
    res = {}
    for k in ["ALL", "span", "multi-span", "arithmetic", "count"]:
        if by[k]:
            em = 100 * sum(x[0] for x in by[k]) / len(by[k])
            f1 = 100 * sum(x[1] for x in by[k]) / len(by[k])
            res[k] = dict(n=len(by[k]), EM=round(em, 2), F1=round(f1, 2))
            print(f"{k:11s} n={len(by[k]):5d}  EM {em:5.1f}  F1 {f1:5.1f}")
    out = os.path.join(a.out, f"eval_{a.eval_split}.json")
    json.dump({"args": vars(a), "results": res,
               "samples": [dict(uid=e["qid"], q=e["question"], gold=e["gold"],
                                raw=r, pred=p)
                           for e, r, p in zip(evald, raw_preds, preds)]},
              open(out, "w"), indent=1)
    print("saved:", out, flush=True)


# ---------------------------------------------------------------- common
def prepare(a):
    import torch
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required. On Kaggle set Accelerator = GPU T4 x2.")
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    return torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "docgraph"], required=True)
    ap.add_argument("--lm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--vision_model", default="google/siglip-base-patch16-512")
    ap.add_argument("--data_root", default="data/tatdqa")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--ocr", action="store_true", help="use the real-OCR cache")
    ap.add_argument("--max_train", type=int, default=0, help="max DOCS for training, 0 = all")
    ap.add_argument("--max_eval", type=int, default=0, help="max DOCS for eval, 0 = all")
    ap.add_argument("--no_calc", action="store_true", help="arithmetic: answer directly (no formula)")
    ap.add_argument("--max_ctx", type=int, default=900, help="token budget for page context")
    ap.add_argument("--max_cell_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate")
    ap.add_argument("--lr_egpre", type=float, default=2e-4, help="EGPRE/RGAT learning rate")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--layers", type=int, default=3, help="RGAT layers")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d_graph", type=int, default=512)
    ap.add_argument("--ctx_tokens", type=int, default=16)
    ap.add_argument("--d_align", type=int, default=256)
    ap.add_argument("--lam_topo", type=float, default=0.1)
    ap.add_argument("--lam_align", type=float, default=0.1)
    ap.add_argument("--cell_mode", choices=["add", "replace"], default="add")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=50)
    a = ap.parse_args()

    torch = prepare(a)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    dev = "cuda"
    dtype = torch.float16
    tok = AutoTokenizer.from_pretrained(a.lm)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    eos = tok.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(a.lm, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=dtype)
    model.to(dev)
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():                 # LoRA weights in fp32 for stable fp16 training
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    lm_embed = model.get_input_embeddings()
    emb_dtype = next(lm_embed.parameters()).dtype
    d_lm = model.config.hidden_size

    siglip, img_proc, egpre = None, None, None
    c_vis = 768
    if a.model == "docgraph":
        from transformers import AutoImageProcessor
        img_proc = AutoImageProcessor.from_pretrained(a.vision_model)
        siglip = FrozenSigLIP(a.vision_model, dtype=dtype).to(dev)
        c_vis = siglip.out_dim
        print(f"vision: {a.vision_model}  dim {c_vis}", flush=True)
        egpre = EGPRE(d_lm, c_vis, d_g=a.d_graph, heads=a.heads, layers=a.layers,
                      k_ctx=a.ctx_tokens, d_align=a.d_align).to(dev)
        print(f"EGPRE + RGAT params: {sum(p.numel() for p in egpre.parameters()) / 1e6:.1f} M",
              flush=True)

    # ---- data (identical uid/questions filtering for both models)
    metas = load_metas(a.data_root, a.train_split, a.ocr)
    graphs = load_graphs(a.data_root, a.train_split, a.ocr)
    train = load_examples(metas, graphs, a.max_train, train_mode=True,
                          calc=not a.no_calc)
    emetas = load_metas(a.data_root, a.eval_split, a.ocr)
    egraphs = load_graphs(a.data_root, a.eval_split, a.ocr)
    evald = load_examples(emetas, egraphs, a.max_eval, train_mode=False,
                          calc=not a.no_calc)
    rdir = sub_dirs(a.ocr)[0]
    train = [e for e in train if os.path.exists(
        os.path.join(a.data_root, rdir, a.train_split, e["uid"] + ".png"))]
    evald = [e for e in evald if os.path.exists(
        os.path.join(a.data_root, rdir, a.eval_split, e["uid"] + ".png"))]
    if not train:
        sys.exit("ERROR: no training examples (parse data first).")
    if not evald:
        sys.exit("ERROR: no eval examples (parse data first).")
    print(f"train docs: {len(set(e['uid'] for e in train))} | train questions: {len(train)} | "
          f"eval docs: {len(set(e['uid'] for e in evald))} | eval questions: {len(evald)} | "
          f"ocr: {a.ocr} | model: {a.model}", flush=True)

    vocab = {}
    for examples, mets, grs, split in ((train, metas, graphs, a.train_split),
                                       (evald, emetas, egraphs, a.eval_split)):
        for e in examples:
            key = (split, e["uid"])
            if key not in vocab:
                vocab[key] = build_page_cache(mets[e["uid"]], grs[e["uid"]], tok,
                                              a.max_ctx, a.max_cell_tokens)
    del metas, graphs, emetas, egraphs

    head_ids = tok(HEAD, add_special_tokens=False).input_ids
    head_first = head_ids[0]
    prefix_ids = tok(PAGE_PREFIX, add_special_tokens=False).input_ids

    # per-example short pieces (question tail + target); page context stays shared
    for examples in (train, evald):
        for e in examples:
            e["_tail_ids"] = tok(f"\nQuestion: {e['question']}\nAnswer:",
                                 add_special_tokens=False).input_ids
            e["_tgt_ids"] = tok(" " + e["target"], add_special_tokens=False).input_ids + [eos]

    def embed_ids(ids):
        t = torch.as_tensor(ids, dtype=torch.long, device=dev)
        with torch.no_grad():
            return lm_embed(t)

    # ---- eval helper (shared generation loop)
    def evaluate():
        model.config.use_cache = True
        model.eval()
        if egpre is not None:
            egpre.eval()
        preds = [""] * len(evald)
        te = time.time()
        with torch.no_grad():
            for i in range(0, len(evald), a.eval_bs):
                chunk = evald[i:i + a.eval_bs]
                if a.model == "docgraph":
                    emb, att, _, _, _, _ = make_batch(chunk, a.eval_split, with_target=False)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model.generate(inputs_embeds=emb, attention_mask=att,
                                             max_new_tokens=96, do_sample=False,
                                             pad_token_id=pad)
                    Lp = emb.size(1)
                    if out.size(1) > 96:
                        out = out[:, Lp:]
                    elif out.size(1) > Lp and (bool((out[:, 0] == pad).any())
                                               or bool((out[:, 0] == head_first).any())):
                        out = out[:, Lp:]
                else:
                    ps = [head_ids + vocab[(a.eval_split, e["uid"])]["ctx_ids"] + e["_tail_ids"]
                          for e in chunk]
                    L = max(len(p) for p in ps)
                    ids = torch.full((len(ps), L), pad)
                    att = torch.zeros((len(ps), L), dtype=torch.long)
                    for k, p in enumerate(ps):
                        ids[k, L - len(p):] = torch.tensor(p)
                        att[k, L - len(p):] = 1
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                                             max_new_tokens=96, do_sample=False,
                                             pad_token_id=pad)
                    out = out[:, L:]
                for k in range(len(chunk)):
                    preds[i + k] = tok.decode(out[k], skip_special_tokens=True).strip()
                print(f"eval {min(i + a.eval_bs, len(evald))}/{len(evald)}  "
                      f"{time.time() - te:.0f}s", flush=True)
        raw_preds = preds
        final = [finalize_prediction(p) for p in raw_preds]
        save_eval(a, evald, raw_preds, final)

    # ================================================================ baseline
    if a.model == "baseline":
        def encode_base(e):
            p = head_ids + vocab[(a.train_split, e["uid"])]["ctx_ids"] + e["_tail_ids"]
            return p, e["_tgt_ids"]

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
        total = a.epochs * math.ceil(len(train) / (a.bs * a.grad_accum))
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else
            0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler("cuda")

        def collate_base(items):
            # LEFT padding: answer tokens sit at the end, so logits only for the last K
            L = max(len(p) + len(t) for p, t in items)
            ids = torch.full((len(items), L), pad)
            lab = torch.full((len(items), L), -100)
            att = torch.zeros((len(items), L), dtype=torch.long)
            for k, (p, t) in enumerate(items):
                n = len(p) + len(t)
                ids[k, L - n:] = torch.tensor(p + t)
                lab[k, L - len(t):] = torch.tensor(t)
                att[k, L - n:] = 1
            K = max(len(t) for _, t in items) + 1
            return ids.to(dev), att.to(dev), lab.to(dev), K

        state_path = os.path.join(a.out, "train_state.pt")
        start_ep, start_pos, step = 0, 0, 0
        if os.path.exists(state_path):
            from safetensors.torch import load_file
            from peft import set_peft_model_state_dict
            last = os.path.join(a.out, "last")
            if os.path.isfile(os.path.join(last, "adapter_model.safetensors")):
                st = torch.load(state_path, map_location="cpu", weights_only=False)
                set_peft_model_state_dict(model, load_file(
                    os.path.join(last, "adapter_model.safetensors")))
                for p in model.parameters():
                    if p.requires_grad:
                        p.data = p.data.float()
                opt.load_state_dict(st["opt"])
                sched.load_state_dict(st["sched"])
                scaler.load_state_dict(st["scaler"])
                start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
                print(f"RESUMED baseline at step {step} (epoch {start_ep + 1}, example {start_pos})",
                      flush=True)

        model.config.use_cache = False
        model.train()
        micro, t0, run = 0, time.time(), 0.0
        for ep in range(start_ep, a.epochs):
            order = list(range(len(train)))
            random.Random(1000 * a.seed + 1234 + ep).shuffle(order)
            first = start_pos if ep == start_ep else 0
            for i in range(first, len(order), a.bs):
                ids, att, lab, K = collate_base(
                    [encode_base(train[j]) for j in order[i:i + a.bs]])
                pos = (att.cumsum(-1) - 1).clamp(min=0)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=ids, attention_mask=att, position_ids=pos,
                                   logits_to_keep=K).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.size(-1)),
                    lab[:, -(K - 1):].reshape(-1), ignore_index=-100) / a.grad_accum
                scaler.scale(loss).backward()
                run += loss.item()
                micro += 1
                if micro % a.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                    if step % a.log_every == 0:
                        print(f"ep {ep+1} step {step}/{total} loss {run/a.log_every:.4f} "
                              f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s",
                              flush=True)
                        run = 0.0
                    if step % a.save_every == 0:
                        model.save_pretrained(os.path.join(a.out, "last"))
                        torch.save({"epoch": ep, "pos": i + a.bs, "step": step,
                                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                                    "scaler": scaler.state_dict()},
                                   state_path + ".tmp")
                        os.replace(state_path + ".tmp", state_path)
                        print(f"checkpoint saved at step {step}", flush=True)
            model.save_pretrained(os.path.join(a.out, "last"))
            torch.save({"epoch": ep + 1, "pos": 0, "step": step,
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict()}, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
            print(f"saved adapter after epoch {ep+1} -> {a.out}", flush=True)
        evaluate()
        return

    # ================================================================ docgraph
    def load_image(path):
        from PIL import Image
        with Image.open(path) as im:
            return im.convert("RGB")

    def mean_pool(ids, mask):
        e = embed_ids(ids)
        m = mask.unsqueeze(-1).to(e.dtype)
        return (e.float() * m.float()).sum(1) / m.float().sum(1).clamp(min=1.0)

    def table_states(examples, split):
        uids = []
        for e in examples:
            if e["uid"] not in uids:
                uids.append(e["uid"])
        Bt = len(uids)
        imgs = [load_image(os.path.join(a.data_root, rdir, split, u + ".png"))
                for u in uids]
        pixel = img_proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
        with torch.no_grad():
            feat = siglip(pixel)

        boxes, batch_nodes, text_ids, text_masks = [], [], [], []
        eidx, etype, eattr = [], [], []
        ptr = 0
        for t, uid in enumerate(uids):
            tc = vocab[(split, uid)]
            nodes = tc["n_nodes"]
            boxes.append(torch.tensor(tc["boxes"], dtype=torch.float32, device=dev))
            batch_nodes.append(torch.full((nodes,), t, dtype=torch.long, device=dev))
            T = max(1, max((len(x) for x in tc["cell_text_ids"]), default=1))
            ids = torch.zeros(nodes, T, dtype=torch.long)
            msk = torch.zeros_like(ids)
            for i, x in enumerate(tc["cell_text_ids"]):
                if x:
                    ids[i, :len(x)] = torch.tensor(x)
                    msk[i, :len(x)] = 1
            text_ids.append(ids.to(dev))
            text_masks.append(msk.to(dev))
            eidx.append(torch.tensor(tc["edge_index"], dtype=torch.long,
                                     device=dev).view(2, -1) + ptr)
            etype.append(torch.tensor(tc["edge_type"], dtype=torch.long, device=dev).view(-1))
            eattr.append(torch.tensor(tc["edge_attr"], dtype=torch.float32,
                                      device=dev).view(-1, 6))
            ptr += nodes

        text_emb = torch.cat([mean_pool(i, m) for i, m in zip(text_ids, text_masks)], 0)
        edge_index = torch.cat(eidx, dim=1)
        edge_type = torch.cat(etype)
        edge_attr = torch.cat(eattr)
        batch_nodes = torch.cat(batch_nodes)
        with torch.autocast("cuda", dtype=torch.float16):
            out = egpre(feat, torch.cat(boxes), text_emb, batch_nodes,
                        edge_index, edge_type, edge_attr)
        zs = list(out["z"].split(torch.bincount(batch_nodes, minlength=Bt).tolist()))
        states = {}
        for t, uid in enumerate(uids):
            tc = vocab[(split, uid)]
            states[uid] = {
                "z": zs[t].to(emb_dtype),
                "ctx": out["ctx"][t].to(emb_dtype),
                "ctx_ids": tc["ctx_ids"],
                "node_map": tc["node_map"],
                "replace_chunks": tc["replace_chunks"],
            }
        aux = dict(h=out["h"], u=out["u"], edge_index=edge_index,
                   edge_type=edge_type, batch_nodes=batch_nodes)
        return states, aux

    def example_prompt(ex, st):
        parts = [embed_ids(head_ids), st["ctx"]]
        if a.cell_mode == "add":
            ctx_emb = embed_ids(st["ctx_ids"])
            nm = torch.tensor(st["node_map"], dtype=torch.long, device=dev)
            if nm.numel():
                z_tok = st["z"][nm.clamp(min=0)]
                keep = (nm >= 0).unsqueeze(-1).to(z_tok.dtype)
                ctx_emb = ctx_emb + z_tok * keep
            parts.append(ctx_emb)
        else:
            parts.append(embed_ids(prefix_ids))
            used = 0
            for kind, ids, node in st["replace_chunks"]:
                if kind == "node":
                    if used + 1 > a.max_ctx:
                        break
                    parts.append(st["z"][node].view(1, -1))
                    used += 1
                else:
                    e = embed_ids(ids)
                    if used + e.size(0) > a.max_ctx:
                        e = e[:a.max_ctx - used]
                    if e.size(0):
                        parts.append(e)
                        used += e.size(0)
                    if used >= a.max_ctx:
                        break
        parts.append(embed_ids(ex["_tail_ids"]))
        return torch.cat(parts, dim=0)

    def make_batch(examples, split, with_target=True):
        states, aux = table_states(examples, split)
        prompts = [example_prompt(e, states[e["uid"]]) for e in examples]
        targets = []
        if with_target:
            for e in examples:
                targets.append(torch.tensor(e["_tgt_ids"], dtype=torch.long, device=dev))
        B = len(examples)
        L = max(p.size(0) + (targets[k].numel() if with_target else 0)
                for k, p in enumerate(prompts))
        K = (max(t.numel() for t in targets) if with_target else 0) + 1
        rows = []
        for k, p in enumerate(prompts):
            row = torch.cat([p, embed_ids(targets[k])], 0) if with_target else p
            rows.append(torch.nn.functional.pad(row, (0, 0, L - row.size(0), 0)))
        emb = torch.stack(rows, 0)
        att = torch.zeros(B, L, dtype=torch.long, device=dev)
        lab = torch.full((B, L), -100, dtype=torch.long, device=dev)
        for k, p in enumerate(prompts):
            n = p.size(0)
            if with_target:
                t = targets[k]
                n += t.numel()
                lab[k, L - t.numel():] = t
            att[k, L - n:] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        return emb, att, lab, K, pos, aux

    params = [p for p in model.parameters() if p.requires_grad] + \
             [p for p in egpre.parameters()]
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": a.lr},
        {"params": [p for p in egpre.parameters()], "lr": a.lr_egpre},
    ], weight_decay=0.01)
    total = a.epochs * math.ceil(len(train) / (a.bs * a.grad_accum))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")

    state_path = os.path.join(a.out, "train_state.pt")
    last_adapter = os.path.join(a.out, "last")
    last_egpre = os.path.join(a.out, "egpre.pt")
    start_ep, start_pos, step = 0, 0, 0
    if (os.path.exists(state_path) and os.path.isdir(last_adapter)
            and os.path.isfile(last_egpre)):
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, load_file(
            os.path.join(last_adapter, "adapter_model.safetensors")))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        egpre.load_state_dict(torch.load(last_egpre, map_location=dev, weights_only=True))
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
        print(f"RESUMED docgraph at step {step} (epoch {start_ep + 1}, example {start_pos})",
              flush=True)

    def save_state(ep, pos, stp):
        model.save_pretrained(last_adapter)
        torch.save(egpre.state_dict(), last_egpre)
        torch.save({"epoch": ep, "pos": pos, "step": stp,
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    model.config.use_cache = False
    model.train()
    egpre.train()
    micro, t0, run_ce, run_lt, run_la, run_n = 0, time.time(), 0.0, 0.0, 0.0, 0
    for ep in range(start_ep, a.epochs):
        order = list(range(len(train)))
        random.Random(1000 * a.seed + 1234 + ep).shuffle(order)
        first = start_pos if ep == start_ep else 0
        for i in range(first, len(order), a.bs):
            exs = [train[j] for j in order[i:i + a.bs]]
            emb, att, lab, K, pos, aux = make_batch(exs, a.train_split, with_target=True)
            with torch.autocast("cuda", dtype=torch.float16):
                try:
                    logits = model(inputs_embeds=emb, attention_mask=att,
                                   position_ids=pos, logits_to_keep=K).logits
                except (TypeError, ValueError):           # older transformers
                    logits = model(inputs_embeds=emb, attention_mask=att,
                                   position_ids=pos).logits
                logits = logits[:, -K:]
                ce = torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.size(-1)),
                    lab[:, -(K - 1):].reshape(-1), ignore_index=-100)
                lt = egpre.topo_loss(aux["h"], aux["edge_index"],
                                     aux["edge_type"], aux["batch_nodes"])
                la = egpre.align_loss(aux["u"], aux["h"], aux["batch_nodes"])
                loss = (ce + a.lam_topo * lt + a.lam_align * la) / a.grad_accum
            scaler.scale(loss).backward()
            run_ce += ce.detach().item()
            run_lt += float(lt)
            run_la += float(la)
            run_n += 1
            micro += 1
            if micro % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % a.log_every == 0:
                    n = max(1, run_n)
                    print(f"ep {ep+1} step {step}/{total} ce {run_ce/n:.4f} "
                          f"topo {run_lt/n:.3f} align {run_la/n:.3f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s",
                          flush=True)
                    run_ce = run_lt = run_la = 0.0
                    run_n = 0
                if step % a.save_every == 0:
                    save_state(ep, i + a.bs, step)
                    print(f"checkpoint saved at step {step}", flush=True)
        model.save_pretrained(a.out)
        torch.save(egpre.state_dict(), os.path.join(a.out, "egpre.pt"))
        save_state(ep + 1, 0, step)
        print(f"saved adapter + EGPRE after epoch {ep+1} -> {a.out}", flush=True)

    evaluate()


if __name__ == "__main__":
    main()
