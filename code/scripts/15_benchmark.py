"""Phase G: prefill latency / memory / token benchmark (Gate 4).

Five systems on the same deterministic dev sample:
  structured text baseline (Qwen2.5-0.5B + j00e LoRA)
  flat text baseline       (Qwen2.5-0.5B + j09 LoRA)
  structured DocGraph      (Qwen2.5-0.5B + j00f LoRA + EGPRE + frozen SigLIP)
  patch-token VLM          (SmolVLM-500M-Instruct, 512 px; j48 LoRA if supplied)
  Qwen2-VL-2B-Instruct     (zero-shot above-2B reference)

Method (frozen in PRE_REGISTRATION.md section 7):
  * 200 deterministic dev questions (seeded shuffle, same sample for every system)
  * 20 warmup forwards, then one prefill forward per sample, batch size 1
  * logits_to_keep=1, use_cache=False, torch.no_grad + fp16 autocast
  * torch.cuda.synchronize() around each forward; CPU tokenization, image
    preprocessing and host-to-device copies happen before the timer
  * DocGraph timing includes frozen SigLIP, EGPRE/RGAT, prompt-embedding
    assembly and the LM; patch-VLM timing includes its vision tower and LM
  * peak VRAM is reset after warmup and read after the timed loop
  * EM/F1 are NEVER computed here: they are loaded only from official JSONs
    produced by 09_official_eval.py. Missing official JSON -> null (the
    simplified eval JSON is never used as a paper number).

Examples:
  # full j49 (attach trained adapters/EGPRE and official eval JSONs)
  python scripts/15_benchmark.py --seed 0 --max_samples 200 --warmup 20 \
      --structured_adapter  /kaggle/input/j00e/out/j00e_base_lr2e4_s0 \
      --flat_adapter        /kaggle/input/j09/out/j09_base_flat_s0 \
      --docgraph_adapter    /kaggle/input/j00f/out/j00f_dg_lr2e4_s0 \
      --docgraph_egpre      /kaggle/input/j00f/out/j00f_dg_lr2e4_s0/egpre.pt \
      --vlm_adapter         /kaggle/input/j48/out/j48_vlm_finetune \
      --structured_eval     /kaggle/input/j00e/out/j00e_base_lr2e4_s0/eval_dev.json \
      --flat_eval           /kaggle/input/j09/out/j09_base_flat_s0/eval_dev.json \
      --docgraph_eval       /kaggle/input/j00f/out/j00f_dg_lr2e4_s0/eval_dev.json \
      --patch_vlm_eval      /kaggle/input/j48/out/j48_vlm_finetune/eval_dev.json \
      --out /kaggle/working/out/j49_efficiency/benchmark.json

  # smoke (no trained weights): fresh-init timing only, two systems
  python scripts/15_benchmark.py --systems structured,patch_vlm --allow_fresh \
      --max_samples 2 --warmup 1 --out /kaggle/working/out/j49_smoke/benchmark.json

Gate 4 read (printed and saved):
  DocGraph is an efficiency win only if
    (higher official EM at lower p50 latency)
    or (exactly equal official EM at <= 0.5x p50 latency)
  versus the patch-token VLM. p95 is reported as a sensitivity check, not the
  primary read.
"""
import argparse, gc, glob, importlib.util, json, math, os, random, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

VLM_HEAD = ("Answer the question using the table image and the text. Give the answer; "
            "after '|' give the scale if there is one.\n")
DG_HEAD = ("Answer the question using the table and text. Give the answer; "
           "after '|' give the scale if there is one.\n")
SYSTEMS = ["structured", "flat", "docgraph", "patch_vlm", "qwen2vl"]
NEW_TOKENS = 96  # matches the 04/07/14 eval generation cap


# ---------------------------------------------------------------- small helpers
def _load_module(name, filename):
    path = os.path.join(HERE, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(vals, q):
    """Linear-interpolated percentile (numpy-style; p50 averages the middle pair)."""
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(vals):
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {"n": len(vals),
            "mean": round(sum(vals) / len(vals), 4),
            "p50": round(_pct(vals, 0.50), 4),
            "p95": round(_pct(vals, 0.95), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4)}


def _mem(torch):
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}


def _reset_peak(torch):
    """Clear the allocator and peak counters before loading one system."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("saved:", path, flush=True)


def _resolve_adapter(path):
    """Accept a job dir, its last/ dir, or an adapter_model.safetensors file."""
    if not path:
        return ""
    cands = [path]
    if os.path.isdir(path):
        cands.append(os.path.join(path, "last"))
    for c in cands:
        if os.path.isfile(c):
            c = os.path.dirname(c)
        if os.path.isfile(os.path.join(c, "adapter_model.safetensors")):
            return c
    return None


def _resolve_egpre(path):
    if not path:
        return ""
    cands = [path]
    if os.path.isdir(path):
        cands.append(os.path.join(path, "last"))
    for c in cands:
        if os.path.isfile(c) and c.endswith(".pt"):
            return c
        if os.path.isfile(os.path.join(c, "egpre.pt")):
            return os.path.join(c, "egpre.pt")
    return None


def _official(path):
    """Return (summary, note). Only 09_official_eval.py outputs are accepted."""
    if not path:
        return None, "no official JSON supplied; EM/F1 null (simplified scorer not used)"
    cands = [path]
    if os.path.isdir(path):
        cands += [os.path.join(path, "eval_dev.official.json"),
                  os.path.join(path, "last", "eval_dev.official.json")]
    elif path.endswith(".json") and not path.endswith(".official.json"):
        cands.append(path[:-5] + ".official.json")
    simplified = None
    for c in cands:
        if not os.path.isfile(c):
            continue
        try:
            d = json.load(open(c))
        except Exception as e:
            return None, f"could not read {c}: {e}"
        s = d.get("summary")
        if isinstance(s, dict) and s.get("EM") is not None and s.get("F1") is not None:
            return ({"EM": float(s["EM"]), "F1": float(s["F1"]), "n": s.get("n"),
                     "source": c}, None)
        if "results" in d:
            simplified = c
    if simplified:
        return None, (f"{simplified} is a simplified eval JSON and no sibling "
                      ".official.json exists; not used")
    return None, f"official JSON not found for {path}"


def _image_token_id(processor):
    tid = getattr(processor, "image_token_id", None)
    if tid is not None:
        return int(tid)
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        return None
    for token in (getattr(processor, "image_token", None), "<image>", "<|image_pad|>"):
        if not token:
            continue
        v = tok.convert_tokens_to_ids(token)
        if isinstance(v, int) and v >= 0 and v != getattr(tok, "unk_token_id", None):
            return int(v)
    return None


# ---------------------------------------------------------------- sample selection
def select_samples(a):
    base04 = _load_module("base04", "04_baseline_text.py")
    metas = {}
    for f in sorted(glob.glob(f"data/rendered/{a.split}/*.json")):
        m = json.load(open(f))
        metas[m["uid"]] = m
    qinfo = {}
    for tu, m in metas.items():
        img = f"data/rendered/{a.split}/{tu}.png"
        for q in m.get("questions", []):
            qinfo[q["uid"]] = (tu, img, q)

    struct = base04.load_examples(a.split, True, 0, train_mode=False, calc=True,
                                  serialize="structured", noise_cer=0.0)
    flat = base04.load_examples(a.split, True, 0, train_mode=False, calc=True,
                                serialize="flat", noise_cer=0.0)
    struct_by = {e["uid"]: e for e in struct}
    flat_by = {e["uid"]: e for e in flat}

    need_graphs = "docgraph" in a.systems
    graphs = None
    dg_by = {}
    if need_graphs:
        dg07 = _load_module("dg07", "07_train_docgraph.py")
        graphs = dg07.load_graphs(a.split)
        dg_ex = dg07.load_examples(metas, graphs, True, 0, train_mode=False, calc=True)
        dg_by = {e["qid"]: e for e in dg_ex}

    cands = []
    for e in struct:
        qid = e["uid"]
        info = qinfo.get(qid)
        if info is None:
            continue
        tu, img, _ = info
        if not os.path.isfile(img):
            continue
        if need_graphs and (tu not in graphs or qid not in dg_by):
            continue
        cands.append({"qid": qid, "table_uid": tu, "img": img,
                      "question": e["question"], "par": e["par"]})
    if not cands:
        sys.exit("ERROR: no benchmark candidates with rendered images/graphs; "
                 "run 02_render_tables.py and 03_build_graph.py first")

    rng = random.Random(a.seed)
    rng.shuffle(cands)
    n = min(a.max_samples, len(cands))
    selected = cands[:n]
    for s in selected:
        assert s["qid"] in struct_by and s["qid"] in flat_by, s["qid"]
        if need_graphs:
            assert s["qid"] in dg_by, s["qid"]
    meta = {
        "split": a.split,
        "method": "seeded_shuffle_then_first_N",
        "seed": a.seed,
        "n_candidates": len(cands),
        "n_selected": len(selected),
        "n_unique_tables": len({s["table_uid"] for s in selected}),
        "uids": [s["qid"] for s in selected],
    }
    print(f"benchmark sample: {len(selected)} questions | "
          f"{meta['n_unique_tables']} tables | candidates {len(cands)} | "
          f"seed {a.seed}", flush=True)
    return selected, struct_by, flat_by, dg_by, metas, graphs, meta


# ---------------------------------------------------------------- model loaders
def load_text_peft(a, torch, dtype, adapter, allow_fresh):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    if adapter is None:
        raise FileNotFoundError("adapter path supplied but adapter_model.safetensors not found")
    if not adapter and not allow_fresh:
        raise FileNotFoundError("no adapter supplied; pass the trained job dir or --allow_fresh")
    try:
        base = AutoModelForCausalLM.from_pretrained(a.base_model, dtype=dtype)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=dtype)
    base.to("cuda")
    model = get_peft_model(base, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    loaded = False
    if adapter:
        set_peft_model_state_dict(
            model, load_file(os.path.join(adapter, "adapter_model.safetensors")))
        loaded = True
    model.eval()
    return model, loaded


def load_vlm_peft(a, torch, dtype, adapter, allow_fresh):
    vlm14 = _load_module("vlm14", "14_train_patch_vlm.py")
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    if adapter is None:
        raise FileNotFoundError("vlm adapter path supplied but adapter_model.safetensors not found")
    if not adapter and a.require_vlm_adapter:
        raise FileNotFoundError("--require_vlm_adapter set but no j48 adapter supplied")
    base = vlm14.load_vlm_model(a.vlm_model, dtype, torch).to("cuda")
    if not adapter:
        for p in base.parameters():
            p.requires_grad_(False)
        base.eval()
        return base, False, vlm14
    model = get_peft_model(base, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=vlm14.VLM_LORA_TARGET))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not names or not all("text_model.layers" in n for n in names):
        raise RuntimeError("VLM LoRA matched outside the text model layers")
    set_peft_model_state_dict(
        model, load_file(os.path.join(adapter, "adapter_model.safetensors")))
    model.eval()
    return model, True, vlm14


def load_qwen_vl(a, torch, dtype):
    try:
        from transformers import AutoModelForImageTextToText as cls
    except ImportError:
        from transformers import Qwen2VLForConditionalGeneration as cls
    try:
        model = cls.from_pretrained(a.qwen_vl_model, dtype=dtype)
    except TypeError:
        model = cls.from_pretrained(a.qwen_vl_model, torch_dtype=dtype)
    model.to("cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


# ---------------------------------------------------------------- timing
def timed_run(torch, items, to_gpu, forward, warmup, dtype):
    for i in range(warmup):
        g = to_gpu(items[i % len(items)])
        torch.cuda.synchronize()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            forward(g)
        torch.cuda.synchronize()
        del g
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    lat = []
    for it in items:
        g = to_gpu(it)
        torch.cuda.synchronize()          # H2D done, not timed
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            forward(g)
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
        del g
    torch.cuda.synchronize()
    return lat, _mem(torch)


def timed_generate(torch, items, to_gpu, generate, warmup, dtype):
    for i in range(warmup):
        g = to_gpu(items[i % len(items)])
        torch.cuda.synchronize()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            generate(g)
        torch.cuda.synchronize()
        del g
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    lat = []
    for it in items:
        g = to_gpu(it)
        torch.cuda.synchronize()          # H2D done, not timed
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            generate(g)
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
        del g
    torch.cuda.synchronize()
    return lat, _mem(torch)


def gen_extra(lat, mem, ntok):
    return {
        "generate_latency_ms": _stats([1000.0 * x for x in lat]),
        "generate_throughput_samples_per_s": round(len(lat) / max(sum(lat), 1e-9), 3),
        "generate_peak_allocated_gb": mem["peak_allocated_gb"],
        "generate_peak_reserved_gb": mem["peak_reserved_gb"],
        "generate_max_new_tokens": ntok,
        "generate_timing": ("end-to-end greedy generate() until EOS or "
                            "max_new_tokens; batch size 1; fp16 autocast; "
                            "CPU preprocessing/H2D excluded"),
    }


def finish_row(name, label, mode, model_name, precision, params_total,
               params_trainable, items, lat, mem, official, notes, extra=None):
    lat_ms = [1000.0 * x for x in lat]
    prompt = [int(x["prompt_tokens"]) for x in items]
    image = [int(x.get("image_tokens", 0)) for x in items]
    vision = [int(x.get("vision_tokens", 0)) for x in items]
    row = {
        "name": name,
        "label": label,
        "status": "ok",
        "mode": mode,
        "model": model_name,
        "precision": precision,
        "params_total": int(params_total),
        "params_trainable": int(params_trainable),
        "n_samples": len(items),
        "latency_ms": _stats(lat_ms),
        "throughput_samples_per_s": round(len(lat) / max(sum(lat), 1e-9), 3),
        "prompt_tokens": _stats(prompt),
        "image_tokens": _stats(image),
        "vision_tokens": _stats(vision),
        "peak_allocated_gb": mem["peak_allocated_gb"],
        "peak_reserved_gb": mem["peak_reserved_gb"],
        "official": official[0] if official else None,
        "official_note": official[1] if official else None,
        "notes": notes,
        "timing": ("prefill forward only; batch size 1; use_cache=False; "
                   "logits_to_keep=1; fp16 autocast; CPU preprocessing/H2D excluded"),
    }
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------- systems
def bench_text(a, selected, ex_by_qid, adapter, official, torch, dtype,
               name, label, serialize):
    base04 = _load_module("base04", "04_baseline_text.py")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    items = []
    for s in selected:
        ex = ex_by_qid[s["qid"]]
        ids = base04.encode(tok, ex, a.max_ctx, with_target=False)
        items.append({"ids": ids, "prompt_tokens": len(ids),
                      "image_tokens": 0, "vision_tokens": 0})
    _reset_peak(torch)
    model, loaded = load_text_peft(a, torch, dtype, adapter, a.allow_fresh)
    load_mem = _mem(torch)

    def to_gpu(it):
        ids = torch.tensor([it["ids"]], dtype=torch.long, device="cuda")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def forward(g):
        try:
            model(**g, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(**g, use_cache=False)

    def gen(g):
        model.generate(**g, max_new_tokens=NEW_TOKENS,
                       do_sample=False, pad_token_id=tok.pad_token_id)

    lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mode = "fine-tuned (LoRA)" if loaded else "fresh-init timing-only"
    notes = [f"serialize={serialize}", "Qwen2.5-0.5B-Instruct text prompt"]
    if not loaded:
        notes.append("adapter missing; timing only, no paper EM claim")
    return finish_row(name, label, mode, a.base_model,
                      "fp16 weights, fp16 autocast (LoRA fp32)",
                      total, trainable, items, lat, mem, official, notes,
                      extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
                             **gen_extra(glat, gmem, NEW_TOKENS)})


def bench_docgraph(a, selected, dg_by, metas, graphs, adapter, egpre_path,
                   official, torch, dtype):
    dg07 = _load_module("dg07", "07_train_docgraph.py")
    from docgraph_model import EGPRE, FrozenSigLIP
    from transformers import AutoTokenizer, AutoImageProcessor
    from PIL import Image

    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    img_proc = AutoImageProcessor.from_pretrained(a.vision_model)
    head_ids = tok(DG_HEAD, add_special_tokens=False).input_ids
    head_t = torch.tensor(head_ids, dtype=torch.long)

    caches, items = {}, []
    for s in selected:
        tu = s["table_uid"]
        if tu not in caches:
            caches[tu] = dg07.build_table_cache(
                metas[tu], graphs[tu], tok, True, a.max_ctx, a.max_cell_tokens,
                a.docgraph_serialize)
        tc = caches[tu]
        ex = dg_by[s["qid"]]
        with Image.open(s["img"]) as im:
            pixel = img_proc(images=[im.convert("RGB")],
                             return_tensors="pt")["pixel_values"][0]
        N = tc["n_nodes"]
        T = max(1, max((len(x) for x in tc["cell_text_ids"]), default=1))
        ids = torch.zeros(N, T, dtype=torch.long)
        msk = torch.zeros_like(ids)
        for i, x in enumerate(tc["cell_text_ids"]):
            if x:
                ids[i, :len(x)] = torch.tensor(x)
                msk[i, :len(x)] = 1
        tail_ids = tok(f"\nQuestion: {ex['question']}\nAnswer:",
                       add_special_tokens=False).input_ids
        prompt_tokens = len(head_ids) + a.ctx_tokens + len(tc["ctx_ids"]) + len(tail_ids)
        patch = 16
        vision_tokens = (pixel.shape[-2] // patch) * (pixel.shape[-1] // patch)
        items.append({
            "pixel": pixel,
            "boxes": torch.tensor(tc["boxes"], dtype=torch.float32),
            "text_ids": ids,
            "text_masks": msk,
            "edge_index": torch.tensor(tc["edge_index"], dtype=torch.long).view(2, -1),
            "edge_type": torch.tensor(tc["edge_type"], dtype=torch.long),
            "edge_attr": torch.tensor(tc["edge_attr"], dtype=torch.float32).view(-1, 6),
            "node_map": torch.tensor(tc["node_map"], dtype=torch.long),
            "ctx_ids": torch.tensor(tc["ctx_ids"], dtype=torch.long),
            "head_ids": head_t,
            "tail_ids": torch.tensor(tail_ids, dtype=torch.long),
            "prompt_tokens": prompt_tokens,
            "image_tokens": 0,
            "vision_tokens": vision_tokens,
        })

    _reset_peak(torch)
    model, loaded = load_text_peft(a, torch, dtype, adapter, a.allow_fresh)
    lm_embed = model.get_input_embeddings()
    emb_dtype = next(lm_embed.parameters()).dtype
    d_lm = model.config.hidden_size
    siglip = FrozenSigLIP(a.vision_model, dtype=dtype).to("cuda")
    egpre = EGPRE(d_lm, siglip.out_dim, d_g=a.d_graph, heads=a.heads,
                  layers=a.layers, k_ctx=a.ctx_tokens, d_align=a.d_align).to("cuda")
    egpre_loaded = False
    if egpre_path is None:
        raise FileNotFoundError("egpre path supplied but egpre.pt not found")
    if egpre_path:
        egpre.load_state_dict(torch.load(egpre_path, map_location="cuda",
                                         weights_only=True))
        egpre_loaded = True
    elif not a.allow_fresh:
        raise FileNotFoundError("no EGPRE supplied; pass the j00f egpre.pt or --allow_fresh")
    egpre.eval()
    load_mem = _mem(torch)

    def embed_ids(ids):
        with torch.no_grad():
            return lm_embed(ids)

    def mean_pool(ids, mask):
        e = embed_ids(ids)
        m = mask.unsqueeze(-1).to(e.dtype)
        return (e.float() * m.float()).sum(1) / m.float().sum(1).clamp(min=1.0)

    def to_gpu(it):
        out = {}
        for k, v in it.items():
            if not torch.is_tensor(v):
                continue
            if k in ("boxes", "edge_attr"):
                out[k] = v.to("cuda")
            elif k == "pixel":
                out[k] = v.to("cuda", dtype=dtype)
            else:
                out[k] = v.to("cuda")
        return out

    def prompt_emb(g):
        feat = siglip(g["pixel"].unsqueeze(0))
        text_emb = mean_pool(g["text_ids"], g["text_masks"])
        nodes = g["text_ids"].size(0)
        batch_nodes = torch.zeros(nodes, dtype=torch.long, device="cuda")
        out = egpre(feat, g["boxes"], text_emb, batch_nodes,
                    g["edge_index"], g["edge_type"], g["edge_attr"])
        z = out["z"].to(emb_dtype)
        ctx = out["ctx"][0].to(emb_dtype)
        head = embed_ids(g["head_ids"])
        ctx_emb = embed_ids(g["ctx_ids"])
        nm = g["node_map"]
        z_tok = z[nm.clamp(min=0)]
        keep = (nm >= 0).unsqueeze(-1).to(z_tok.dtype)
        ctx_emb = ctx_emb + z_tok * keep
        tail = embed_ids(g["tail_ids"])
        return torch.cat([head, ctx, ctx_emb, tail], dim=0).unsqueeze(0)

    def forward(g):
        emb = prompt_emb(g)
        L = emb.size(1)
        att = torch.ones(1, L, dtype=torch.long, device="cuda")
        pos = torch.arange(L, dtype=torch.long, device="cuda").unsqueeze(0)
        try:
            model(inputs_embeds=emb, attention_mask=att, position_ids=pos,
                  use_cache=False, logits_to_keep=1)
        except TypeError:
            model(inputs_embeds=emb, attention_mask=att, position_ids=pos,
                  use_cache=False)

    def gen(g):
        emb = prompt_emb(g)
        att = torch.ones(1, emb.size(1), dtype=torch.long, device="cuda")
        model.generate(inputs_embeds=emb, attention_mask=att,
                       max_new_tokens=NEW_TOKENS, do_sample=False,
                       pad_token_id=tok.pad_token_id)

    lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
    total = (sum(p.numel() for p in model.parameters())
             + sum(p.numel() for p in siglip.parameters())
             + sum(p.numel() for p in egpre.parameters()))
    trainable = (sum(p.numel() for p in model.parameters() if p.requires_grad)
                 + sum(p.numel() for p in egpre.parameters() if p.requires_grad))
    mode = "fine-tuned (LoRA + EGPRE)" if (loaded and egpre_loaded) else "fresh-init timing-only"
    notes = [f"serialize={a.docgraph_serialize}",
             "frozen SigLIP + EGPRE/RGAT + 16 context tokens",
             "cell_mode=add; table text prompt"]
    if not (loaded and egpre_loaded):
        notes.append("adapter/EGPRE missing; timing only, no paper EM claim")
    return finish_row("docgraph", "DocGraph-VLM structured (j00f, seed 0)",
                      mode, a.base_model, "fp16 weights/autocast (LoRA+EGPRE fp32)",
                      total, trainable, items, lat, mem, official, notes,
                      extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
                             **gen_extra(glat, gmem, NEW_TOKENS)})


def bench_vlm(a, selected, adapter, official, torch, dtype):
    vlm14 = _load_module("vlm14", "14_train_patch_vlm.py")
    processor = vlm14.load_processor(a.vlm_model, a.image_size)
    image_tok = _image_token_id(processor)
    tok = processor.tokenizer
    items = []
    for s in selected:
        img = vlm14.open_image(s["img"])
        text = vlm14.vlm_text({"par": s["par"], "question": s["question"]}, True)
        chat = vlm14.chat_prompt(processor, text)
        inp = processor(text=[chat], images=[img], padding=True, return_tensors="pt")
        input_ids = inp["input_ids"]
        image_tokens = int((input_ids == image_tok).sum()) if image_tok is not None else 0
        pv = inp["pixel_values"]
        patch = getattr(processor.image_processor, "patch_size", 16)
        if not isinstance(patch, int):
            patch = 16
        vision_tokens = (pv.shape[-2] // patch) * (pv.shape[-1] // patch)
        item = {k: v for k, v in inp.items() if torch.is_tensor(v)}
        item.update({"prompt_tokens": int(input_ids.shape[1]),
                     "image_tokens": image_tokens,
                     "vision_tokens": vision_tokens})
        items.append(item)
    _reset_peak(torch)
    model, loaded, _ = load_vlm_peft(a, torch, dtype, adapter, a.allow_fresh)
    load_mem = _mem(torch)

    def to_gpu(it):
        return {k: (v.to("cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda"))
                for k, v in it.items() if torch.is_tensor(v)}

    def forward(g):
        try:
            model(**g, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(**g, use_cache=False)

    def gen(g):
        model.generate(**g, max_new_tokens=NEW_TOKENS, do_sample=False,
                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)

    lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mode = "fine-tuned (LoRA)" if loaded else "zero-shot"
    notes = ["table is an image (table text not given)",
             f"{a.image_size}px longest edge, no image splitting",
             "vision tower + connector frozen; LoRA on LM layers"]
    if not loaded:
        notes.append("no j48 adapter supplied; row is zero-shot, not the fine-tuned reference")
    return finish_row("patch_vlm", "Patch-token VLM SmolVLM-500M-Instruct 512px",
                      mode, a.vlm_model, "fp16 weights/autocast (LoRA fp32)",
                      total, trainable, items, lat, mem, official, notes,
                      extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
                             **gen_extra(glat, gmem, NEW_TOKENS)})


def bench_qwen_vl(a, selected, official, torch, dtype):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.qwen_vl_model)
    image_tok = _image_token_id(processor)
    items = []
    for s in selected:
        img = _open_image(s["img"])
        text = VLM_HEAD
        if s["par"]:
            text += "Text:\n" + s["par"] + "\n"
        text += f"Question: {s['question']}\nAnswer:"
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": text}]}]
        chat = processor.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False)
        inp = processor(text=[chat], images=[img], padding=True, return_tensors="pt")
        input_ids = inp["input_ids"]
        image_tokens = int((input_ids == image_tok).sum()) if image_tok is not None else 0
        grid = inp.get("image_grid_thw")
        merge = int(getattr(processor.image_processor, "merge_size", 2))
        vision_tokens = int(grid.prod()) // (merge * merge) if grid is not None else 0
        item = {k: v for k, v in inp.items() if torch.is_tensor(v)}
        item.update({"prompt_tokens": int(input_ids.shape[1]),
                     "image_tokens": image_tokens,
                     "vision_tokens": vision_tokens})
        items.append(item)
    _reset_peak(torch)
    model = load_qwen_vl(a, torch, dtype)
    load_mem = _mem(torch)

    def to_gpu(it):
        return {k: (v.to("cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda"))
                for k, v in it.items() if torch.is_tensor(v)}

    def forward(g):
        try:
            model(**g, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(**g, use_cache=False)

    def gen(g):
        model.generate(**g, max_new_tokens=NEW_TOKENS, do_sample=False)

    lat, mem = timed_run(torch, items, to_gpu, forward, a.warmup, dtype)
    glat, gmem = timed_generate(torch, items, to_gpu, gen, a.warmup, dtype)
    total = sum(p.numel() for p in model.parameters())
    notes = ["zero-shot above-2B reference (not evaluated here)",
             "dynamic Qwen2-VL image resolution",
             "official EM/F1 null unless a verified official JSON is supplied"]
    return finish_row("qwen2vl", "Qwen2-VL-2B-Instruct zero-shot reference",
                      "zero-shot", a.qwen_vl_model,
                      "fp16 weights, fp16 autocast", total, 0,
                      items, lat, mem, official, notes,
                      extra={"load_peak_allocated_gb": load_mem["peak_allocated_gb"],
                             "load_peak_reserved_gb": load_mem["peak_reserved_gb"],
                             **gen_extra(glat, gmem, NEW_TOKENS)})


def _open_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


# ---------------------------------------------------------------- Gate 4
def gate4(rows):
    dg = next((r for r in rows if r.get("name") == "docgraph" and r.get("status") == "ok"), None)
    vlm = next((r for r in rows if r.get("name") == "patch_vlm" and r.get("status") == "ok"), None)
    if dg is None or vlm is None:
        return {"status": "NOT_READABLE",
                "reason": "docgraph or patch_vlm row missing/error"}
    if not str(dg.get("mode", "")).startswith("fine-tuned") \
            or not str(vlm.get("mode", "")).startswith("fine-tuned"):
        return {"status": "NOT_READABLE",
                "reason": ("docgraph or patch_vlm is not a fine-tuned run "
                           "(missing adapter/EGPRE); timing-only/zero-shot rows "
                           "cannot support Gate 4"),
                "docgraph_mode": dg.get("mode"),
                "patch_vlm_mode": vlm.get("mode")}
    dg_em = (dg.get("official") or {}).get("EM")
    vlm_em = (vlm.get("official") or {}).get("EM")
    if dg_em is None or vlm_em is None:
        return {"status": "NOT_READABLE",
                "reason": "official EM missing for docgraph or patch_vlm",
                "docgraph_official_em": dg_em,
                "patch_vlm_official_em": vlm_em}
    dg50, vlm50 = dg["latency_ms"]["p50"], vlm["latency_ms"]["p50"]
    dg95, vlm95 = dg["latency_ms"]["p95"], vlm["latency_ms"]["p95"]
    c1 = bool(dg_em > vlm_em and dg50 < vlm50)
    c2 = bool(dg_em == vlm_em and dg50 <= 0.5 * vlm50)
    p1 = bool(dg_em > vlm_em and dg95 < vlm95)
    p2 = bool(dg_em == vlm_em and dg95 <= 0.5 * vlm95)
    return {
        "status": "PASS" if (c1 or c2) else "FAIL",
        "latency_metric": "p50",
        "docgraph_official_em": dg_em,
        "patch_vlm_official_em": vlm_em,
        "em_delta_docgraph_minus_vlm": round(dg_em - vlm_em, 4),
        "docgraph_p50_ms": dg50,
        "patch_vlm_p50_ms": vlm50,
        "p50_ratio_vlm_over_docgraph": round(vlm50 / max(dg50, 1e-9), 4),
        "condition_higher_em_lower_p50": c1,
        "condition_equal_em_2x_lower_p50": c2,
        "p95_sensitivity": {
            "docgraph_p95_ms": dg95,
            "patch_vlm_p95_ms": vlm95,
            "condition_higher_em_lower_p95": p1,
            "condition_equal_em_2x_lower_p95": p2,
        },
        "note": ("EM values are full-dev official scores from the supplied "
                 "09_official_eval.py JSONs; latency is prefill-only p50. "
                 "Equal EM means exact equality of the two reported official EM values."),
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--systems", default=",".join(SYSTEMS),
                    help="comma list: structured,flat,docgraph,patch_vlm,qwen2vl")
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--vision_model", default="google/siglip-base-patch16-512")
    ap.add_argument("--vlm_model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--qwen_vl_model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--max_ctx", type=int, default=900)
    ap.add_argument("--max_cell_tokens", type=int, default=64)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--docgraph_serialize", choices=["structured", "flat", "shuffle"],
                    default="structured")
    ap.add_argument("--d_graph", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ctx_tokens", type=int, default=16)
    ap.add_argument("--d_align", type=int, default=256)
    ap.add_argument("--structured_adapter", default="")
    ap.add_argument("--flat_adapter", default="")
    ap.add_argument("--docgraph_adapter", default="")
    ap.add_argument("--docgraph_egpre", default="")
    ap.add_argument("--vlm_adapter", default="")
    ap.add_argument("--structured_eval", default="")
    ap.add_argument("--flat_eval", default="")
    ap.add_argument("--docgraph_eval", default="")
    ap.add_argument("--patch_vlm_eval", default="")
    ap.add_argument("--qwen2vl_eval", default="")
    ap.add_argument("--allow_fresh", action="store_true",
                    help="timing-only smoke: create fresh LoRA/EGPRE when weights are absent")
    ap.add_argument("--require_vlm_adapter", action="store_true",
                    help="fail instead of running the patch VLM zero-shot")
    ap.add_argument("--out", default="out/j49_efficiency/benchmark.json")
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("ERROR: the test split is locked until all Kaggle work and the "
                 "configuration are frozen (Phase I, j56). Use --split dev.")

    import torch
    import transformers
    import peft
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required (Kaggle Accelerator = GPU T4 x2).")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[a.dtype]
    a.systems = [s.strip() for s in a.systems.split(",") if s.strip()]
    bad = [s for s in a.systems if s not in SYSTEMS]
    if bad:
        sys.exit(f"ERROR: unknown systems {bad}; choose from {SYSTEMS}")

    adapters = {
        "structured": _resolve_adapter(a.structured_adapter),
        "flat": _resolve_adapter(a.flat_adapter),
        "docgraph": _resolve_adapter(a.docgraph_adapter),
        "vlm": _resolve_adapter(a.vlm_adapter),
    }
    egpre = _resolve_egpre(a.docgraph_egpre)
    official = {
        "structured": _official(a.structured_eval),
        "flat": _official(a.flat_eval),
        "docgraph": _official(a.docgraph_eval),
        "patch_vlm": _official(a.patch_vlm_eval),
        "qwen2vl": _official(a.qwen2vl_eval),
    }

    meta = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_count": torch.cuda.device_count(),
        "gpu_total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "python": sys.version.split()[0],
        "batch_size": 1,
        "warmup": a.warmup,
        "n_samples": None,
        "use_cache": False,
        "logits_to_keep": 1,
        "max_new_tokens": NEW_TOKENS,
        "autocast_dtype": a.dtype,
        "timing": ("torch.cuda.synchronize around one prefill forward; CPU "
                   "tokenization/image preprocessing and H2D excluded"),
        "generate_timing": ("torch.cuda.synchronize around one greedy generate() "
                            "call to EOS or max_new_tokens; batch size 1; CPU "
                            "tokenization/image preprocessing and H2D excluded"),
        "memory": ("load_peak_* = peak after loading one system (before warmup); "
                   "peak_* = max allocated/reserved after warmup, reset before the "
                   "timed prefill loop; generate_peak_* = max allocated/reserved "
                   "after the generate warmup, reset before the timed generate loop"),
        "weights": {
            "structured_adapter": adapters["structured"] or None,
            "flat_adapter": adapters["flat"] or None,
            "docgraph_adapter": adapters["docgraph"] or None,
            "docgraph_egpre": egpre or None,
            "vlm_adapter": adapters["vlm"] or None,
        },
        "official_sources": {k: (v[0]["source"] if v[0] else None) for k, v in official.items()},
        "official_notes": {k: v[1] for k, v in official.items()},
    }
    print(json.dumps({k: meta[k] for k in ("gpu", "gpu_count", "torch",
                                           "transformers", "peft")}, indent=1), flush=True)

    selected, struct_by, flat_by, dg_by, metas, graphs, sel_meta = select_samples(a)
    meta["n_samples"] = len(selected)
    meta["selection"] = sel_meta

    rows, errors = [], []
    for name in a.systems:
        try:
            if name == "structured":
                row = bench_text(a, selected, struct_by, adapters["structured"],
                                 official["structured"], torch, dtype,
                                 "structured", "Structured text baseline (j00e, seed 0)",
                                 "structured")
            elif name == "flat":
                row = bench_text(a, selected, flat_by, adapters["flat"],
                                 official["flat"], torch, dtype,
                                 "flat", "Flat text baseline (j09, seed 0)", "flat")
            elif name == "docgraph":
                row = bench_docgraph(a, selected, dg_by, metas, graphs,
                                     adapters["docgraph"], egpre,
                                     official["docgraph"], torch, dtype)
            elif name == "patch_vlm":
                row = bench_vlm(a, selected, adapters["vlm"],
                                official["patch_vlm"], torch, dtype)
            else:
                row = bench_qwen_vl(a, selected, official["qwen2vl"], torch, dtype)
            rows.append(row)
            print(f"\n[{name}] {row['mode']} | p50 {row['latency_ms']['p50']} ms "
                  f"p95 {row['latency_ms']['p95']} ms | "
                  f"gen p50 {row.get('generate_latency_ms', {}).get('p50')} ms "
                  f"gen peak {row.get('generate_peak_allocated_gb')} GB | "
                  f"prompt {row['prompt_tokens']['mean']} tok | "
                  f"peak {row['peak_allocated_gb']} GB | "
                  f"EM {None if not row['official'] else row['official']['EM']}",
                  flush=True)
        except Exception as e:
            traceback.print_exc()
            errors.append({"system": name, "error": f"{type(e).__name__}: {e}"})
            rows.append({"name": name, "status": "error",
                         "error": f"{type(e).__name__}: {e}"})
        gc.collect()
        torch.cuda.empty_cache()

    g4 = gate4(rows)
    out = {
        "args": vars(a),
        "meta": meta,
        "selection": sel_meta,
        "systems": rows,
        "gate4": g4,
        "status": "complete" if not errors else "partial",
        "errors": errors,
    }
    print("\n=== Gate 4 ===")
    print(json.dumps(g4, indent=1))
    _write_json(a.out, out)
    if errors:
        print("WARNING: partial benchmark; inspect errors", flush=True)


if __name__ == "__main__":
    main()
