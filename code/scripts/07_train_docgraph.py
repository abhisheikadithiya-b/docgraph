"""Step 5b: DocGraph-VLM training + evaluation.

Same data / prompt / targets / scorer as 04_baseline_text.py, so the comparison
is like-for-like. Adds:
  * frozen SigLIP vision tower -> 7x7 RoIAlign feature per cell
  * layout graph -> RGAT state h_i
  * EGPRE fusion -> z_i per cell (visual + graph + 2D position), plus 16 global tokens

Cell modes:
  add (default)  keep each cell's text tokens and add z_i to their embeddings
  replace        replace each cell with one z_i token (the paper-draft design)

Quick debug (~10-20 min on a T4, 2 tables):
  python scripts/07_train_docgraph.py --max_train 2 --max_eval 2 --epochs 1 \
      --eval_bs 1 --log_every 1 --out /kaggle/working/docgraph_smoke

50-table debug:
  python scripts/07_train_docgraph.py --max_train 50 --max_eval 50 --epochs 1 \
      --out /kaggle/working/docgraph_debug

Full:
  python scripts/07_train_docgraph.py --epochs 2 --out /kaggle/working/docgraph05
"""
import argparse, glob, json, math, os, random, re, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tatqa_utils import (make_train_target, finalize_prediction, ordered_rows,
                         apply_noise, keep_uid, cell_text)
from docgraph_model import EGPRE, FrozenSigLIP


# ---------------------------------------------------------------- data
def ans_to_text(ans, scale):
    a = " ; ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
    return a + (f" | {scale}" if scale else "")


def load_metas(split, noise_cer=0.0):
    metas = {}
    for f in sorted(glob.glob(f"data/rendered/{split}/*.json")):
        m = json.load(open(f))
        if noise_cer:
            apply_noise(m, noise_cer)
        metas[m["uid"]] = m
    return metas


def load_graphs(split):
    graphs = {}
    try:
        f = open(f"data/graphs/{split}.jsonl")
    except FileNotFoundError:
        sys.exit(f"ERROR: data/graphs/{split}.jsonl missing. Run:\n"
                 f"  python scripts/03_build_graph.py --split {split}")
    with f:
        for line in f:
            g = json.loads(line)
            graphs[g["uid"]] = g
    return graphs


def table_text_with_spans(meta, mode="structured"):
    """Exactly the baseline's linearize(), plus char span per cell id.

    Baseline:
        rows[row] = [(col, text), ...]
        "\\n".join(" | ".join(text for _, text in sorted(rows[row])))
    """
    rows = ordered_rows(meta["cells"], mode, meta.get("uid", ""))
    sep = " " if mode == "flat" else " | "
    row_sep = " " if mode == "flat" else "\n"

    parts, spans, pos = [], {}, 0
    for ri, (_, items) in enumerate(rows):
        for k, c in enumerate(items):
            text = cell_text(c, mode)
            start = pos
            parts.append(text)
            pos += len(text)
            spans[c["id"]] = (start, pos)
            if k + 1 < len(items):
                parts.append(sep)
                pos += len(sep)
        if ri + 1 < len(rows):
            parts.append(row_sep)
            pos += len(row_sep)
    return "".join(parts), spans


def build_table_cache(meta, graph, tok, use_par, max_ctx, max_cell_tokens,
                      serialize="structured"):
    """Tokenize the exact baseline context once + remember which token is which cell."""
    table_text, spans = table_text_with_spans(meta, serialize)
    par = "\n".join(meta.get("paragraphs", [])) if use_par else ""
    ctx_text = "Table:\n" + table_text + (("\nText:\n" + par) if par else "")

    enc = tok(ctx_text, add_special_tokens=False, truncation=True,
              max_length=max_ctx, return_offsets_mapping=True)
    ctx_ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])

    shift = len("Table:\n")
    node_ids = list(graph["node_cell_ids"])
    node_pos = {cid: i for i, cid in enumerate(node_ids)}
    cell_spans = []
    for cid in node_ids:
        s, e = spans.get(cid, (0, 0))
        if e > s:
            cell_spans.append((s + shift, e + shift, node_pos[cid]))

    # one node index per context token (-1 = prefix / separator / paragraph)
    node_map = []
    for s, e in offsets:
        best_n, best_ov = -1, 0
        if e > s:
            for cs, ce, n in cell_spans:
                ov = min(e, ce) - max(s, cs)
                if ov > best_ov:
                    best_n, best_ov = n, ov
        node_map.append(best_n)

    cell_by_id = {c["id"]: c for c in meta["cells"]}
    cell_text_ids = []
    for cid in node_ids:
        ids = tok(cell_by_id[cid]["text"], add_special_tokens=False,
                  truncation=True, max_length=max_cell_tokens).input_ids
        cell_text_ids.append(ids)

    # one-token-per-cell layout for --cell_mode replace
    cell_order = [cell_by_id[cid] for cid in node_ids]
    rows = ordered_rows(cell_order, serialize, meta.get("uid", ""))
    sep = " " if serialize == "flat" else " | "
    row_sep = " " if serialize == "flat" else "\n"
    replace_chunks = []
    for ri, (_, items) in enumerate(rows):
        for k, c in enumerate(items):
            replace_chunks.append(("cell", [], node_pos[c["id"]]))
            if k + 1 < len(items):
                replace_chunks.append(
                    ("sep", tok(sep, add_special_tokens=False).input_ids, -1))
        if ri + 1 < len(rows):
            replace_chunks.append(
                ("sep", tok(row_sep, add_special_tokens=False).input_ids, -1))

    return {
        "ctx_ids": ctx_ids,
        "node_map": node_map,
        "cell_text_ids": cell_text_ids,
        "n_nodes": len(node_ids),
        "boxes": [cell_by_id[cid]["box"] for cid in node_ids],
        "edge_index": graph["edge_index"],
        "edge_type": graph["edge_type"],
        "edge_attr": graph["edge_attr"],
        "replace_chunks": replace_chunks,
    }


def load_examples(metas, graphs, use_par, max_docs=0, train_mode=False, calc=True,
                  train_frac=1.0):
    uids = [u for u in sorted(metas) if u in graphs]
    if max_docs:
        uids = uids[:max_docs]
    if train_mode and train_frac < 1.0:
        uids = [u for u in uids if keep_uid(u, train_frac)]
    out = []
    for uid in uids:
        m = metas[uid]
        par = "\n".join(m.get("paragraphs", [])) if use_par else ""
        for q in m["questions"]:
            gold = ans_to_text(q["answer"], q.get("scale"))
            target = gold
            if calc and q["answer_type"] == "arithmetic":
                t = make_train_target(q)
                if t is None and train_mode:
                    continue
                if t is not None:
                    target = t
            out.append(dict(uid=uid, qid=q["uid"], question=q["question"], target=target,
                            gold=gold, type=q["answer_type"], par=par))
    return out


# ---------------------------------------------------------------- metrics
def _norm(s):
    s = re.sub(r"[\$,%]", "", s.lower().strip())
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" \"'").rstrip(" .;:")            # same fix as the patched baseline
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


# ---------------------------------------------------------------- trainer
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--vision_model", default="google/siglip-base-patch16-512")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--max_train", type=int, default=0, help="max TABLES for training, 0 = all")
    ap.add_argument("--max_eval", type=int, default=0, help="max TABLES for evaluation, 0 = all")
    ap.add_argument("--no_paragraphs", action="store_true")
    ap.add_argument("--no_calc", action="store_true", help="arithmetic: answer directly (no formula)")
    ap.add_argument("--no_graph", action="store_true", help="ablation: no graph edges")
    ap.add_argument("--no_vision", action="store_true", help="ablation: no SigLIP (zero feature map)")
    ap.add_argument("--zero_boxes", action="store_true", help="post-hoc: zero cell boxes before EGPRE")
    ap.add_argument("--cell_mode", choices=["add", "replace"], default="add")
    ap.add_argument("--max_ctx", type=int, default=900, help="token budget for table + paragraphs")
    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle", "shuffle_rc"],
                    default="structured", help="how the table is written into the prompt")
    ap.add_argument("--seed", type=int, default=0, help="model init / dropout / data order")
    ap.add_argument("--noise_cer", type=float, default=0.0,
                    help="OCR-like character corruption rate applied to input text (0 = clean)")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="deterministic fraction of training TABLES (low-data study; same across seeds)")
    ap.add_argument("--max_cell_tokens", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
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
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--out", default="checkpoints/docgraph")
    ap.add_argument("--adapter", default="", help="LoRA adapter folder to load (eval/resume)")
    ap.add_argument("--egpre", default="", help="egpre.pt to load (eval/resume)")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing train_state.pt")
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoImageProcessor
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required. On Kaggle set Accelerator = GPU T4 x2.")
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    dtype = torch.float16

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    eos = tok.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype)
    model.to(dev)
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    lm_embed = model.get_input_embeddings()
    emb_dtype = next(lm_embed.parameters()).dtype
    d_lm = model.config.hidden_size

    siglip, img_proc, c_vis = None, None, 768
    if not a.no_vision:
        img_proc = AutoImageProcessor.from_pretrained(a.vision_model)
        siglip = FrozenSigLIP(a.vision_model, dtype=dtype).to(dev)
        c_vis = siglip.out_dim
        print(f"vision: {a.vision_model}  dim {c_vis}", flush=True)

    egpre = EGPRE(d_lm, c_vis, d_g=a.d_graph, heads=a.heads, layers=a.layers,
                  k_ctx=a.ctx_tokens, d_align=a.d_align).to(dev)
    print(f"EGPRE + RGAT params: {sum(p.numel() for p in egpre.parameters()) / 1e6:.1f} M", flush=True)

    def embed_ids(ids):
        """Frozen token embeddings; [n, d]."""
        t = torch.as_tensor(ids, dtype=torch.long, device=dev)
        with torch.no_grad():
            return lm_embed(t)

    def mean_pool(ids, mask):
        e = embed_ids(ids)
        m = mask.unsqueeze(-1).to(e.dtype)
        return (e.float() * m.float()).sum(1) / m.float().sum(1).clamp(min=1.0)

    def load_adapter(path):
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, load_file(os.path.join(path, "adapter_model.safetensors")))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print("loaded adapter from", path, flush=True)

    def load_egpre(path):
        egpre.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        print("loaded EGPRE from", path, flush=True)

    state_path = os.path.join(a.out, "train_state.pt")
    last_adapter = os.path.join(a.out, "last")
    last_egpre = os.path.join(a.out, "egpre.pt")
    can_resume = (not a.eval_only and not a.fresh and os.path.exists(state_path)
                  and os.path.isdir(last_adapter) and os.path.isfile(last_egpre))

    # ---- load saved weights
    if a.eval_only:
        adapter_dir = a.adapter or last_adapter
        egpre_path = a.egpre or last_egpre
        if not os.path.isfile(os.path.join(adapter_dir, "adapter_model.safetensors")) \
                or not os.path.isfile(egpre_path):
            sys.exit(f"ERROR: need {adapter_dir}/adapter_model.safetensors and {egpre_path}")
        load_adapter(adapter_dir)
        load_egpre(egpre_path)
    elif can_resume:
        load_adapter(last_adapter)
        load_egpre(last_egpre)

    # ---- data: cache each table once (train + eval)
    use_par = not a.no_paragraphs
    tmetas, tgraphs, emetas, egraphs = {}, {}, {}, {}
    train, evald = [], []
    if not a.eval_only:
        tmetas, tgraphs = load_metas(a.train_split, a.noise_cer), load_graphs(a.train_split)
        train = load_examples(tmetas, tgraphs, use_par, a.max_train,
                              train_mode=True, calc=not a.no_calc,
                              train_frac=a.train_frac)
    emetas, egraphs = load_metas(a.eval_split, a.noise_cer), load_graphs(a.eval_split)
    evald = load_examples(emetas, egraphs, use_par, a.max_eval,
                          train_mode=False, calc=not a.no_calc)

    vocab = {}
    for examples, metas, graphs, split in (
            (train, tmetas, tgraphs, a.train_split),
            (evald, emetas, egraphs, a.eval_split)):
        for e in examples:
            key = (split, e["uid"])
            if key not in vocab:
                vocab[key] = build_table_cache(
                    metas[e["uid"]], graphs[e["uid"]], tok,
                    use_par, a.max_ctx, a.max_cell_tokens, a.serialize)
    del tmetas, tgraphs, emetas, egraphs

    train = [e for e in train if (a.train_split, e["uid"]) in vocab
             and os.path.exists(f"data/rendered/{a.train_split}/{e['uid']}.png")]
    evald = [e for e in evald if (a.eval_split, e["uid"]) in vocab
             and os.path.exists(f"data/rendered/{a.eval_split}/{e['uid']}.png")]
    print(f"train questions: {len(train)} | eval questions: {len(evald)} | "
          f"paragraphs: {use_par} | cell_mode: {a.cell_mode}", flush=True)

    head_ids = tok("Answer the question using the table and text. Give the answer; "
                   "after '|' give the scale if there is one.\n",
                   add_special_tokens=False).input_ids
    table_pre_ids = tok("Table:\n", add_special_tokens=False).input_ids
    head_first = head_ids[0]

    def load_image(path):
        with Image.open(path) as im:
            return im.convert("RGB")

    # ---- one table batch: vision + graph -> z, ctx
    def table_states(examples, split):
        uids = []
        for e in examples:
            if e["uid"] not in uids:
                uids.append(e["uid"])
        Bt = len(uids)

        if a.no_vision:
            feat = torch.zeros(Bt, c_vis, 32, 32, device=dev, dtype=dtype)
        else:
            imgs = [load_image(f"data/rendered/{split}/{u}.png") for u in uids]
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

            if not a.no_graph:
                eidx.append(torch.tensor(tc["edge_index"], dtype=torch.long,
                                         device=dev).view(2, -1) + ptr)
                etype.append(torch.tensor(tc["edge_type"], dtype=torch.long,
                                          device=dev).view(-1))
                eattr.append(torch.tensor(tc["edge_attr"], dtype=torch.float32,
                                          device=dev).view(-1, 6))
            ptr += nodes

        text_emb = torch.cat([mean_pool(i, m) for i, m in zip(text_ids, text_masks)], 0)
        if a.no_graph:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=dev)
            edge_type = torch.zeros(0, dtype=torch.long, device=dev)
            edge_attr = torch.zeros(0, 6, dtype=torch.float32, device=dev)
        else:
            edge_index = torch.cat(eidx, dim=1)
            edge_type = torch.cat(etype)
            edge_attr = torch.cat(eattr)
        batch_nodes = torch.cat(batch_nodes)

        with torch.autocast("cuda", dtype=torch.float16):
            boxes_t = torch.cat(boxes)
            if a.zero_boxes:
                boxes_t = torch.zeros_like(boxes_t)
            out = egpre(feat, boxes_t, text_emb, batch_nodes,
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
        """Prompt embeddings: head + 16 context tokens + exact baseline context + tail."""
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
            parts.append(embed_ids(table_pre_ids))
            used = 0
            for kind, ids, node in st["replace_chunks"]:
                if kind == "cell":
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
            if ex["par"] and used < a.max_ctx:
                p_ids = tok("\nText:\n" + ex["par"], add_special_tokens=False
                            ).input_ids[:a.max_ctx - used]
                if p_ids:
                    parts.append(embed_ids(p_ids))

        tail_ids = tok(f"\nQuestion: {ex['question']}\nAnswer:",
                       add_special_tokens=False).input_ids
        parts.append(embed_ids(tail_ids))
        return torch.cat(parts, dim=0)

    def make_batch(examples, split, with_target=True):
        states, aux = table_states(examples, split)
        prompts = [example_prompt(e, states[e["uid"]]) for e in examples]
        targets = []
        if with_target:
            for e in examples:
                ts = tok(" " + e["target"], add_special_tokens=False).input_ids + [eos]
                targets.append(torch.tensor(ts, dtype=torch.long, device=dev))

        B = len(examples)
        L = max(p.size(0) + (targets[k].numel() if with_target else 0)
                for k, p in enumerate(prompts))
        K = (max(t.numel() for t in targets) if with_target else 0) + 1

        rows = []
        for k, p in enumerate(prompts):
            row = torch.cat([p, embed_ids(targets[k])], 0) if with_target else p
            rows.append(F.pad(row, (0, 0, L - row.size(0), 0)))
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

    # ---- optimizer / resume state
    params = [p for p in model.parameters() if p.requires_grad] + \
             [p for p in egpre.parameters()]
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": a.lr},
        {"params": [p for p in egpre.parameters()], "lr": a.lr_egpre},
    ], weight_decay=0.01)
    epochs = 0 if a.eval_only else a.epochs
    total = epochs * math.ceil(len(train) / (a.bs * a.grad_accum)) if train else 0
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")

    start_ep, start_pos, step = 0, 0, 0
    if can_resume:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
        print(f"RESUMED at step {step} (epoch {start_ep + 1}, example {start_pos})", flush=True)

    def save_state(ep, pos, stp):
        model.save_pretrained(last_adapter)
        torch.save(egpre.state_dict(), last_egpre)
        tmp = state_path + ".tmp"
        torch.save({"epoch": ep, "pos": pos, "step": stp, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, tmp)
        os.replace(tmp, state_path)

    # ---- training
    if not a.eval_only:
        model.config.use_cache = False
        model.train()
        egpre.train()
        micro, t0, run_ce, run_lt, run_la = 0, time.time(), 0.0, 0.0, 0.0
        for ep in range(start_ep, epochs):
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
                    ce = F.cross_entropy(
                        logits[:, :-1].float().reshape(-1, logits.size(-1)),
                        lab[:, -(K - 1):].reshape(-1), ignore_index=-100)
                    lt = egpre.topo_loss(aux["h"], aux["edge_index"],
                                         aux["edge_type"], aux["batch_nodes"])
                    la = egpre.align_loss(aux["u"], aux["h"], aux["batch_nodes"])
                    loss = (ce + a.lam_topo * lt + a.lam_align * la) / a.grad_accum
                scaler.scale(loss).backward()
                run_ce += ce.detach().item(); run_lt += float(lt); run_la += float(la)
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
                        n = max(1, micro)
                        print(f"ep {ep+1} step {step}/{total} ce {run_ce/n:.4f} "
                              f"topo {run_lt/n:.3f} align {run_la/n:.3f} "
                              f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s",
                              flush=True)
                        run_ce = run_lt = run_la = 0.0
                        micro = 0
                    if step % a.save_every == 0:
                        save_state(ep, i + a.bs, step)
                        print(f"checkpoint saved at step {step}", flush=True)
            model.save_pretrained(a.out)
            torch.save(egpre.state_dict(), os.path.join(a.out, "egpre.pt"))
            save_state(ep + 1, 0, step)
            print(f"saved adapter + EGPRE after epoch {ep+1} -> {a.out}", flush=True)

    # ---- evaluation
    if not evald:
        print("no eval examples")
        return
    if not a.eval_only:
        final_dir = last_adapter if os.path.isdir(last_adapter) else a.out
        if os.path.isfile(os.path.join(final_dir, "adapter_model.safetensors")):
            load_adapter(final_dir)
    model.config.use_cache = True
    model.eval()
    egpre.eval()

    preds = [""] * len(evald)
    te = time.time()
    with torch.no_grad():
        for i in range(0, len(evald), a.eval_bs):
            chunk = evald[i:i + a.eval_bs]
            emb, att, _, _, _, _ = make_batch(chunk, a.eval_split, with_target=False)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model.generate(inputs_embeds=emb, attention_mask=att,
                                     max_new_tokens=96, do_sample=False, pad_token_id=pad)
            Lp = emb.size(1)
            # Recent transformers return only new tokens when inputs_embeds is used.
            # Older versions prepend the prompt; detect that by length.
            if out.size(1) > 96:
                out = out[:, Lp:]
            elif out.size(1) > Lp and (bool((out[:, 0] == pad).any())
                                       or bool((out[:, 0] == head_first).any())):
                out = out[:, Lp:]
            for k in range(len(chunk)):
                preds[i + k] = tok.decode(out[k], skip_special_tokens=True).strip()
            print(f"eval {min(i + a.eval_bs, len(evald))}/{len(evald)}  "
                  f"{time.time() - te:.0f}s", flush=True)

    raw_preds = preds
    preds = [finalize_prediction(p) for p in raw_preds]
    by = defaultdict(list)
    for e, p in zip(evald, preds):
        by[e["type"]].append(score(p, e["gold"]))
        by["ALL"].append(score(p, e["gold"]))
    print(f"\n=== DocGraph-VLM ({a.cell_mode} cells) | eval on {a.eval_split} ===")
    res = {}
    for k in ["ALL", "span", "multi-span", "arithmetic", "count"]:
        if by[k]:
            em = 100 * sum(x[0] for x in by[k]) / len(by[k])
            f1 = 100 * sum(x[1] for x in by[k]) / len(by[k])
            res[k] = dict(n=len(by[k]), EM=round(em, 2), F1=round(f1, 2))
            print(f"{k:11s} n={len(by[k]):5d}  EM {em:5.1f}  F1 {f1:5.1f}")
    json.dump({"args": vars(a), "results": res,
               "samples": [dict(uid=e.get("qid", e["uid"]), q=e["question"],
                                gold=e["gold"], raw=r, pred=p)
                           for e, r, p in zip(evald, raw_preds, preds)]},
              open(os.path.join(a.out, f"eval_{a.eval_split}.json"), "w"), indent=1)
    print("saved:", os.path.join(a.out, f"eval_{a.eval_split}.json"))


if __name__ == "__main__":
    main()
