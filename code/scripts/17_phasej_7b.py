"""Phase J: local RTX 4070 7B reference (Linux / WSL2 only; run after Phase I).

This script is deliberately separate from the Kaggle 0.5B/1.5B pipeline. It
implements:
  probe         20-step QLoRA timing + inference-speed probe (Qwen2.5-7B, 4-bit)
  zeroshot-text 4-bit zero-shot dev inference, same prompt builder as baseline
  zeroshot-vlm  4-bit zero-shot dev inference with Qwen2-VL-7B on table renders
  qlora         2-epoch QLoRA fine-tune, run ONLY if probe passes <12 h/epoch

Every command writes a JSON with args, measured metadata (parameters, tokens,
latency, peak VRAM), and per-sample predictions. Run 09_official_eval.py on the
eval JSON afterwards for official TAT-QA EM/F1.

Exact commands and the execution order rule are in RUN_PHASEJ.md and
PRE_REGISTRATION.md (section 9c).
"""
import argparse, glob, importlib.util, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _load_baseline():
    spec = importlib.util.spec_from_file_location(
        "baseline04", os.path.join(HERE, "04_baseline_text.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _stats(vals):
    vals = sorted(vals)
    if not vals:
        return {"mean": None, "median": None, "p50": None, "p95": None}
    return {"mean": round(sum(vals) / len(vals), 4),
            "median": round(_pct(vals, 0.5), 4),
            "p50": round(_pct(vals, 0.5), 4),
            "p95": round(_pct(vals, 0.95), 4)}


def _write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("saved:", path, flush=True)


def _require_cuda():
    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required for Phase J (RTX 4070).")
    print("GPU:", torch.cuda.get_device_name(0),
          "| torch", torch.__version__, flush=True)


def _load_4bit_causal(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    kw = dict(quantization_config=bnb, device_map={"": 0})
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, **kw)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.eval()
    return model, tok


def _attach_lora(model, rank):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def _param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": int(total), "params_trainable": int(trainable)}


def _mem():
    import torch
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3)}


def _text_eval(base04, model, tok, evald, a, max_examples=0, reset_peak=True):
    """Greedy generation on evald with the exact baseline prompt builder."""
    import torch
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"
    examples = evald[:max_examples] if max_examples else evald
    raw, preds, lat, ptok, ntok = [], [], [], [], []
    for ex in examples:
        p = base04.encode(tok, ex, a.max_ctx, with_target=False)
        ids = torch.tensor([p], dtype=torch.long, device="cuda")
        att = torch.ones_like(ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=att,
                                 max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out[0, len(p):]
        r = tok.decode(gen, skip_special_tokens=True).strip()
        raw.append(r)
        preds.append(base04.finalize_prediction(r))
        lat.append(dt)
        ptok.append(len(p))
        ntok.append(int(gen.shape[0]))
    meta = {
        "mode": "zero-shot" if not getattr(a, "finetuned", False) else "fine-tuned",
        "quantization": "4bit-nf4-double-quant", "compute_dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0),
        "n_eval": len(examples),
        "prompt_tokens_total": int(sum(ptok)),
        "new_tokens_total": int(sum(ntok)),
        "prompt_tokens_mean": round(sum(ptok) / max(len(ptok), 1), 2),
        "new_tokens_mean": round(sum(ntok) / max(len(ntok), 1), 2),
        "latency_s": _stats(lat),
        "decode_tokens_per_s": round(sum(ntok) / max(sum(lat), 1e-9), 2),
        "vram": _mem(),
    }
    return raw, preds, meta


def _score_and_write(base04, evald, raw, preds, args, meta, out_path):
    from collections import defaultdict
    by = defaultdict(list)
    for e, p in zip(evald, preds):
        s = base04.score(p, e["gold"])
        by[e["type"]].append(s)
        by["ALL"].append(s)
    res = {}
    for k in ["ALL", "span", "multi-span", "arithmetic", "count"]:
        if by[k]:
            em = 100 * sum(x[0] for x in by[k]) / len(by[k])
            f1 = 100 * sum(x[1] for x in by[k]) / len(by[k])
            res[k] = dict(n=len(by[k]), EM=round(em, 2), F1=round(f1, 2))
            print(f"{k:11s} n={len(by[k]):5d}  EM {em:5.1f}  F1 {f1:5.1f}", flush=True)
    obj = {"args": args, "meta": meta, "results": res,
           "samples": [dict(uid=e["uid"], q=e["question"], gold=e["gold"],
                            raw=r, pred=p)
                       for e, r, p in zip(evald, raw, preds)]}
    _write_json(out_path, obj)
    return obj


def cmd_probe(a):
    _require_cuda()
    import torch
    import torch.nn.functional as F
    base04 = _load_baseline()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    model, tok = _load_4bit_causal(a.model)
    load_mem = _mem()
    model = _attach_lora(model, a.rank)
    counts = _param_counts(model)
    print("params:", counts, flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]

    train = base04.load_examples(a.train_split, True, 0, train_mode=True, calc=True,
                                 serialize="structured", noise_cer=0.0, train_frac=1.0)
    evald = base04.load_examples(a.eval_split, True, a.probe_eval_tables,
                                 train_mode=False, calc=True, serialize="structured",
                                 noise_cer=0.0)
    n_train = len(train)
    steps_per_epoch = math.ceil(n_train / (a.bs * a.grad_accum))
    need = a.warmup_steps * a.grad_accum * a.bs + a.timed_steps * a.grad_accum * a.bs
    order = list(range(len(train)))
    random.Random(1000 * a.seed + 1234).shuffle(order)
    probes = [train[i] for i in order[:need]]
    encoded = [base04.encode(tok, e, a.max_ctx) for e in probes]
    print(f"probe examples: {len(encoded)} | train n={n_train} | "
          f"steps/epoch={steps_per_epoch}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
    model.train()
    model.config.use_cache = False
    torch.cuda.reset_peak_memory_stats()

    def run_one_opt_step(batch_start):
        for m in range(a.grad_accum):
            p, t = encoded[batch_start + m]
            L = len(p) + len(t)
            ids = torch.tensor([p + t], dtype=torch.long, device="cuda")
            att = torch.ones_like(ids)
            pos = torch.arange(L, device="cuda").unsqueeze(0)
            K = len(t) + 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos,
                               logits_to_keep=K).logits
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)),
                torch.tensor(t, dtype=torch.long, device="cuda")) / a.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

    cursor = 0
    for _ in range(a.warmup_steps):
        run_one_opt_step(cursor)
        cursor += a.grad_accum
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    step_times = []
    t_all = time.perf_counter()
    for _ in range(a.timed_steps):
        t0 = time.perf_counter()
        run_one_opt_step(cursor)
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        cursor += a.grad_accum
        opt.zero_grad(set_to_none=True)
    wall = time.perf_counter() - t_all
    train_mem = _mem()
    sec_per_step = _stats(step_times)
    proj_epoch_h = sec_per_step["mean"] * steps_per_epoch / 3600.0
    proj_total_h = proj_epoch_h * 2.0
    print(f"sec/step mean {sec_per_step['mean']:.2f} median {sec_per_step['median']:.2f} | "
          f"projected {proj_epoch_h:.2f} h/epoch | train peak "
          f"{train_mem['peak_allocated_gb']} GB", flush=True)

    raw, preds, infer_meta = _text_eval(base04, model, tok, evald, a,
                                        max_examples=a.infer_probe)
    infer_meta["mode"] = "probe timing only (not a reported score)"
    obj = {
        "args": {**vars(a), "model_load": a.model, "mode": "probe"},
        "model": a.model, "quantization": "4bit-nf4-double-quant",
        "compute_dtype": "bfloat16", "seed": a.seed,
        "params": counts,
        "n_train_examples": n_train,
        "bs": a.bs, "grad_accum": a.grad_accum,
        "effective_batch": a.bs * a.grad_accum,
        "steps_per_epoch": steps_per_epoch,
        "warmup_steps": a.warmup_steps, "timed_steps": a.timed_steps,
        "wall_time_s": round(wall, 2),
        "sec_per_step": sec_per_step,
        "projected_epoch_hours": round(proj_epoch_h, 3),
        "projected_two_epoch_hours_excl_eval": round(proj_total_h, 3),
        "gate_epoch_hours": 12.0,
        "gate_probe_pass": bool(proj_epoch_h < 12.0),
        "model_load_vram": load_mem,
        "train_vram": train_mem,
        "inference_probe": {"n": len(raw), **infer_meta},
        "note": "tokenization excluded from step time; inference on first probe examples",
    }
    _write_json(a.out, obj)
    print("PROBE:", json.dumps({k: obj[k] for k in (
        "params", "sec_per_step", "projected_epoch_hours", "gate_probe_pass",
        "train_vram", "inference_probe")}, indent=1), flush=True)


def cmd_zeroshot_text(a):
    _require_cuda()
    import torch
    base04 = _load_baseline()
    model, tok = _load_4bit_causal(a.model)
    load_mem = _mem()
    counts = _param_counts(model)
    evald = base04.load_examples(a.eval_split, True, a.max_tables,
                                 train_mode=False, calc=True, serialize="structured",
                                 noise_cer=0.0)
    raw, preds, meta = _text_eval(base04, model, tok, evald, a)
    meta.update(counts)
    meta["model"] = a.model
    meta["model_load_vram"] = load_mem
    meta["load_peak_allocated_gb"] = load_mem["peak_allocated_gb"]
    _score_and_write(base04, evald, raw, preds, vars(a), meta, a.out)


def _qid_image_map(split):
    mp = {}
    for f in sorted(glob.glob(f"data/rendered/{split}/*.json")):
        m = json.load(open(f))
        for q in m["questions"]:
            mp[q["uid"]] = f[:-5] + ".png"
    return mp


def cmd_zeroshot_vlm(a):
    _require_cuda()
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, BitsAndBytesConfig
    base04 = _load_baseline()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(a.model)
    kw = dict(quantization_config=bnb, device_map={"": 0})
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            a.model, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    load_mem = _mem()
    counts = _param_counts(model)
    evald = base04.load_examples(a.eval_split, True, a.max_tables,
                                 train_mode=False, calc=True, serialize="structured",
                                 noise_cer=0.0)
    img_map = _qid_image_map(a.eval_split)
    torch.cuda.reset_peak_memory_stats()
    raw, preds, lat, ptok, ntok = [], [], [], [], []
    for ex in evald:
        image = Image.open(img_map[ex["uid"]]).convert("RGB")
        text = ("Answer the question using the table image and the text. Give the answer; "
                "after '|' give the scale if there is one.\n")
        if ex["par"]:
            text += "Text:\n" + ex["par"] + "\n"
        text += f"Question: {ex['question']}\nAnswer:"
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": text}]}]
        chat = processor.apply_chat_template(messages, add_generation_prompt=True,
                                             tokenize=False)
        inputs = processor(text=[chat], images=[image], padding=True, return_tensors="pt")
        for k, v in list(inputs.items()):
            if torch.is_tensor(v):
                inputs[k] = (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point()
                             else v.to("cuda"))
        p_len = int(inputs["input_ids"].shape[1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out[0, p_len:]
        r = processor.batch_decode([gen], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0].strip()
        raw.append(r)
        preds.append(base04.finalize_prediction(r))
        lat.append(dt); ptok.append(p_len); ntok.append(int(gen.shape[0]))
    meta = {
        "mode": "zero-shot (image + paragraphs + question; table text not given)",
        "quantization": "4bit-nf4-double-quant", "compute_dtype": "bfloat16",
        "gpu": torch.cuda.get_device_name(0),
        "params_total": counts["params_total"], "params_trainable": counts["params_trainable"],
        "n_eval": len(evald),
        "prompt_tokens_total": int(sum(ptok)), "new_tokens_total": int(sum(ntok)),
        "prompt_tokens_mean": round(sum(ptok) / max(len(ptok), 1), 2),
        "new_tokens_mean": round(sum(ntok) / max(len(ntok), 1), 2),
        "latency_s": _stats(lat),
        "decode_tokens_per_s": round(sum(ntok) / max(sum(lat), 1e-9), 2),
        "vram": _mem(), "model_load_vram": load_mem,
    }
    _score_and_write(base04, evald, raw, preds, vars(a), meta, a.out)


def cmd_qlora(a):
    _require_cuda()
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    base04 = _load_baseline()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    args = {**vars(a), "mode": "fine-tuned"}
    json.dump(args, open(os.path.join(a.out, "args.json"), "w"), indent=1)

    model, tok = _load_4bit_causal(a.model)
    load_mem = _mem()
    model = _attach_lora(model, a.rank)
    counts = _param_counts(model)
    print("params:", counts, flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]

    train = base04.load_examples(a.train_split, True, a.max_train, train_mode=True,
                                 calc=True, serialize="structured", noise_cer=0.0,
                                 train_frac=1.0)
    evald = base04.load_examples(a.eval_split, True, a.max_eval, train_mode=False,
                                 calc=True, serialize="structured", noise_cer=0.0)
    print(f"train questions: {len(train)} | eval questions: {len(evald)}", flush=True)
    enc = [base04.encode(tok, e, a.max_ctx) for e in train]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
    total = a.epochs * math.ceil(len(enc) / (a.bs * a.grad_accum))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    state_path = os.path.join(a.out, "train_state.pt")
    last_dir = os.path.join(a.out, "last")

    def load_adapter(path):
        set_peft_model_state_dict(model, load_file(os.path.join(path, "adapter_model.safetensors")))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print("loaded adapter from", path, flush=True)

    def save_state(ep, pos, step):
        os.makedirs(last_dir, exist_ok=True)
        model.save_pretrained(last_dir)
        tmp = state_path + ".tmp"
        torch.save({"epoch": ep, "pos": pos, "step": step,
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp)
        os.replace(tmp, state_path)

    start_ep, start_pos, step = 0, 0, 0
    if os.path.exists(state_path) and not a.fresh:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        load_adapter(last_dir)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
        print(f"RESUMED at step {step} (epoch {start_ep + 1}, example {start_pos})", flush=True)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    model.config.use_cache = False
    t0 = time.time()
    run = 0.0
    for ep in range(start_ep, a.epochs):
        order = list(range(len(enc)))
        random.Random(1000 * a.seed + 1234 + ep).shuffle(order)
        first = start_pos if ep == start_ep else 0
        i = first
        while i < len(order):
            for _ in range(a.grad_accum):
                if i >= len(order):
                    break
                p, t = enc[order[i]]
                L = len(p) + len(t)
                ids = torch.tensor([p + t], dtype=torch.long, device="cuda")
                att = torch.ones_like(ids)
                pos = torch.arange(L, device="cuda").unsqueeze(0)
                K = len(t) + 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids, attention_mask=att, position_ids=pos,
                                   logits_to_keep=K).logits
                loss = F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.size(-1)),
                    torch.tensor(t, dtype=torch.long, device="cuda")) / a.grad_accum
                loss.backward()
                run += float(loss.detach()) * a.grad_accum
                i += 1
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0:
                print(f"ep {ep + 1} step {step}/{total} loss {run / a.log_every:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                run = 0.0
            if step % a.save_every == 0:
                save_state(ep, i, step)
                print(f"checkpoint saved at step {step}", flush=True)
        model.save_pretrained(a.out)
        save_state(ep + 1, 0, step)
        print(f"saved adapter after epoch {ep + 1} -> {a.out}", flush=True)

    train_seconds = time.time() - t0
    train_mem = _mem()
    print(f"training finished in {train_seconds:.0f}s; train peak "
          f"{train_mem['peak_allocated_gb']} GB", flush=True)
    a.finetuned = True
    raw, preds, meta = _text_eval(base04, model, tok, evald, a)
    meta.update({k: counts[k] for k in counts})
    meta["model"] = a.model
    meta["lr"] = a.lr
    meta["epochs"] = a.epochs
    meta["bs"] = a.bs
    meta["grad_accum"] = a.grad_accum
    meta["train_seconds"] = round(train_seconds, 1)
    meta["train_vram"] = train_mem
    meta["model_load_vram"] = load_mem
    _score_and_write(base04, evald, raw, preds, args, meta,
                     os.path.join(a.out, "eval_dev.json"))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, eval_only=False):
        p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
        p.add_argument("--eval_split", default="dev")
        p.add_argument("--max_ctx", type=int, default=900)
        p.add_argument("--max_new_tokens", type=int, default=96)
        p.add_argument("--seed", type=int, default=0)
        if not eval_only:
            p.add_argument("--train_split", default="train")
            p.add_argument("--max_train", type=int, default=0)
            p.add_argument("--max_eval", type=int, default=0)

    p = sub.add_parser("probe")
    common(p)
    p.add_argument("--out", default="phasej/probe.json")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--warmup_steps", type=int, default=2)
    p.add_argument("--timed_steps", type=int, default=20)
    p.add_argument("--probe_eval_tables", type=int, default=10)
    p.add_argument("--infer_probe", type=int, default=20)

    p = sub.add_parser("zeroshot-text")
    common(p, eval_only=True)
    p.add_argument("--max_tables", type=int, default=0)
    p.add_argument("--out", default="phasej/qwen25_7b_zeroshot_dev.json")

    p = sub.add_parser("zeroshot-vlm")
    p.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    p.add_argument("--eval_split", default="dev")
    p.add_argument("--max_ctx", type=int, default=900)
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_tables", type=int, default=0)
    p.add_argument("--out", default="phasej/qwen2vl_7b_zeroshot_dev.json")

    p = sub.add_parser("qlora")
    common(p)
    p.add_argument("--out", default="phasej/qwen25_7b_qlora_s0")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--fresh", action="store_true")
    return ap


def main():
    a = build_parser().parse_args()
    if a.cmd == "probe":
        cmd_probe(a)
    elif a.cmd == "zeroshot-text":
        cmd_zeroshot_text(a)
    elif a.cmd == "zeroshot-vlm":
        cmd_zeroshot_vlm(a)
    elif a.cmd == "qlora":
        cmd_qlora(a)
    else:
        sys.exit("unknown command")


if __name__ == "__main__":
    main()
