"""Step 3: TEXT-ONLY baseline (auto-resumes from <out>/train_state.pt after a disconnect) = the number DocGraph-VLM must beat.
Linearized table (+ paragraphs) + question -> answer, LoRA fine-tuning of a small LLM.

Quick debug run (~10 min on T4):
  python scripts/04_baseline_text.py --model Qwen/Qwen2.5-0.5B-Instruct --max_train 500 --max_eval 200 --epochs 1
Real run:
  python scripts/04_baseline_text.py --model Qwen/Qwen2.5-0.5B-Instruct --epochs 2 --out /content/drive/MyDrive/docgraph/baseline05
Later (bigger):  --model Qwen/Qwen2.5-1.5B-Instruct --grad_ckpt --bs 2 --grad_accum 8

NOTE: metrics here are a simplified EM/F1 (answer + scale). For paper numbers, switch to the
official TAT-QA evaluation script later.
"""
import argparse, glob, json, math, os, random, re, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import Counter, defaultdict
from tatqa_utils import (make_train_target, finalize_prediction, ordered_rows,
                         apply_noise, keep_uid, cell_text)


# ---------------- data ----------------
def linearize(meta, mode="structured"):
    rows = ordered_rows(meta["cells"], mode, meta.get("uid", ""))
    if mode == "flat":
        return " ".join(cell_text(c, mode) for _, cells in rows for c in cells)
    return "\n".join(" | ".join(cell_text(c, mode) for c in cells) for _, cells in rows)


def ans_to_text(ans, scale):
    a = " ; ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
    return a + (f" | {scale}" if scale else "")


def load_examples(split, use_par, max_docs=0, train_mode=False, calc=True,
                  serialize="structured", noise_cer=0.0, train_frac=1.0):
    files = sorted(glob.glob(f"data/rendered/{split}/*.json"))
    if max_docs:
        files = files[:max_docs]
    out = []
    for f in files:
        m = json.load(open(f))
        if train_mode and not keep_uid(m.get("uid", ""), train_frac):
            continue
        if noise_cer:
            apply_noise(m, noise_cer)
        table = linearize(m, serialize)
        par = "\n".join(m.get("paragraphs", [])) if use_par else ""
        for q in m["questions"]:
            gold = ans_to_text(q["answer"], q.get("scale"))
            target = gold
            if calc and q["answer_type"] == "arithmetic":
                t = make_train_target(q)          # 'CALC: formula | scale' or None
                if t is None and train_mode:
                    continue                      # unverifiable derivation: skip for training only
                if t is not None:
                    target = t
            out.append(dict(uid=q["uid"], table=table, par=par, question=q["question"],
                            target=target, gold=gold, type=q["answer_type"]))
    return out


def encode(tok, ex, max_ctx, with_target=True):
    head = tok("Answer the question using the table and text. Give the answer; "
               "after '|' give the scale if there is one.\n", add_special_tokens=False).input_ids
    ctx_text = "Table:\n" + ex["table"] + (("\nText:\n" + ex["par"]) if ex["par"] else "")
    ctx = tok(ctx_text, add_special_tokens=False).input_ids[:max_ctx]
    tail = tok(f"\nQuestion: {ex['question']}\nAnswer:", add_special_tokens=False).input_ids
    prompt = head + ctx + tail
    if not with_target:
        return prompt
    tgt = tok(" " + ex["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return prompt, tgt


# ---------------- metrics ----------------
def _norm(s):
    s = re.sub(r"[\$,%]", "", s.lower().strip())
    s = re.sub(r"\s+", " ", s).strip()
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


# ---------------- train / eval ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--max_train", type=int, default=0, help="max TABLES for training, 0 = all")
    ap.add_argument("--max_eval", type=int, default=0, help="max TABLES for eval, 0 = all")
    ap.add_argument("--no_paragraphs", action="store_true")
    ap.add_argument("--no_calc", action="store_true", help="arithmetic: answer directly (no formula)")
    ap.add_argument("--max_ctx", type=int, default=900)
    ap.add_argument("--serialize", choices=["structured", "flat", "shuffle", "shuffle_rc"],
                    default="structured", help="how the table is written into the prompt")
    ap.add_argument("--seed", type=int, default=0, help="model init / dropout / data order")
    ap.add_argument("--noise_cer", type=float, default=0.0,
                    help="OCR-like character corruption rate applied to input text (0 = clean)")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="deterministic fraction of training TABLES (low-data study; same across seeds)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--out", default="checkpoints/baseline")
    ap.add_argument("--adapter", default="", help="folder with a saved LoRA adapter to start from")
    ap.add_argument("--eval_only", action="store_true", help="skip training, just evaluate (--adapter)")
    ap.add_argument("--save_every", type=int, default=200, help="checkpoint every N optimizer steps")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16)
    model.to(dev)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():          # LoRA weights in fp32 for stable fp16 training
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    def load_adapter(path):
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, load_file(os.path.join(path, "adapter_model.safetensors")))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print("loaded adapter from", path)

    if a.adapter:
        load_adapter(a.adapter)

    use_par = not a.no_paragraphs
    train = [] if a.eval_only else load_examples(a.train_split, use_par, a.max_train, train_mode=True, calc=not a.no_calc, serialize=a.serialize, noise_cer=a.noise_cer, train_frac=a.train_frac)
    evald = load_examples(a.eval_split, use_par, a.max_eval, train_mode=False, calc=not a.no_calc, serialize=a.serialize, noise_cer=a.noise_cer)
    print(f"train questions: {len(train)} | eval questions: {len(evald)} | paragraphs: {use_par}")
    enc = [encode(tok, e, a.max_ctx) for e in train]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    epochs = 0 if a.eval_only else a.epochs
    total = epochs * math.ceil(len(enc) / (a.bs * a.grad_accum))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")

    def collate(items):
        # LEFT padding: answer tokens sit at the end, so we only need logits for the last K positions
        L = max(len(p) + len(t) for p, t in items)
        ids = torch.full((len(items), L), pad); lab = torch.full((len(items), L), -100)
        att = torch.zeros((len(items), L), dtype=torch.long)
        for k, (p, t) in enumerate(items):
            n = len(p) + len(t)
            ids[k, L - n:] = torch.tensor(p + t)
            lab[k, L - len(t):] = torch.tensor(t)
            att[k, L - n:] = 1
        K = max(len(t) for _, t in items) + 1
        return ids.to(dev), att.to(dev), lab.to(dev), K

    state_path = os.path.join(a.out, "train_state.pt")

    def save_state(ep, pos, step):
        model.save_pretrained(os.path.join(a.out, "last"))
        torch.save({"epoch": ep, "pos": pos, "step": step, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    start_ep, start_pos, step = 0, 0, 0
    if not a.eval_only and os.path.exists(state_path):          # auto-resume after a disconnect
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        load_adapter(os.path.join(a.out, "last"))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
        print(f"RESUMED at step {step} (epoch {start_ep + 1}, example {start_pos})", flush=True)

    micro, t0, run = 0, time.time(), 0.0
    model.config.use_cache = False
    model.train()
    for ep in range(start_ep, epochs):
        order = list(range(len(enc))); random.Random(1000 * a.seed + 1234 + ep).shuffle(order)   # same order on resume
        first = start_pos if ep == start_ep else 0
        for i in range(first, len(order), a.bs):
            ids, att, lab, K = collate([enc[j] for j in order[i:i + a.bs]])
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos,
                               logits_to_keep=K).logits            # [B, K, vocab] only
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)),
                lab[:, -(K - 1):].reshape(-1), ignore_index=-100) / a.grad_accum
            scaler.scale(loss).backward()
            run += loss.item(); micro += 1
            if micro % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 25 == 0:
                    print(f"ep {ep+1} step {step}/{total} loss {run/25:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
                    run = 0.0
                if step % a.save_every == 0:
                    save_state(ep, i + a.bs, step)
                    print(f"checkpoint saved at step {step}", flush=True)
        model.save_pretrained(a.out)
        save_state(ep + 1, 0, step)
        print(f"saved adapter after epoch {ep+1} -> {a.out}", flush=True)

    # ---------- evaluation ----------
    model.config.use_cache = True
    model.eval(); tok.padding_side = "left"
    preds = []
    with torch.no_grad():
        for i in range(0, len(evald), a.eval_bs):
            chunk = evald[i:i + a.eval_bs]
            ps = [encode(tok, e, a.max_ctx, with_target=False) for e in chunk]
            L = max(len(p) for p in ps)
            ids = torch.full((len(ps), L), pad); att = torch.zeros((len(ps), L), dtype=torch.long)
            for k, p in enumerate(ps):
                ids[k, L - len(p):] = torch.tensor(p); att[k, L - len(p):] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                                     max_new_tokens=96, do_sample=False, pad_token_id=pad)
            preds += [tok.decode(out[k, L:], skip_special_tokens=True).strip() for k in range(len(ps))]

    raw_preds = preds
    preds = [finalize_prediction(p) for p in raw_preds]       # run formulas through Python
    by = defaultdict(list)
    for e, p in zip(evald, preds):
        by[e["type"]].append(score(p, e["gold"])); by["ALL"].append(score(p, e["gold"]))
    print(f"\n=== {a.model} | eval on {a.eval_split} ===")
    res = {}
    for k in ["ALL", "span", "multi-span", "arithmetic", "count"]:
        if by[k]:
            em = 100 * sum(x[0] for x in by[k]) / len(by[k]); f1 = 100 * sum(x[1] for x in by[k]) / len(by[k])
            res[k] = dict(n=len(by[k]), EM=round(em, 2), F1=round(f1, 2))
            print(f"{k:11s} n={len(by[k]):5d}  EM {em:5.1f}  F1 {f1:5.1f}")
    json.dump({"args": vars(a), "results": res,
               "samples": [dict(uid=e["uid"], q=e["question"], gold=e["gold"], raw=r, pred=p)
                           for e, r, p in zip(evald, raw_preds, preds)]},
              open(os.path.join(a.out, f"eval_{a.eval_split}.json"), "w"), indent=1)
    print("saved:", os.path.join(a.out, f"eval_{a.eval_split}.json"))


if __name__ == "__main__":
    main()
