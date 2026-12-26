"""Phase G: patch-token VLM fine-tune (SmolVLM-500M-Instruct, 512 px).

Pre-registered scope-cuttable reference for Gate 4. It sees the rendered table
image (resized to 512 px, no image splitting -> 64 visual tokens) plus the same
paragraph text and question as the text-only baseline, and is trained with the
same protocol: 2 epochs, bs 2, grad_accum 8, LoRA r=16 / alpha=32 / dropout
0.05, LR 2e-4 (frozen from A0), 96 new tokens at eval, greedy decoding.
Vision tower + connector stay frozen; LoRA is applied only to the LM layers.
Table text is NOT given to this model (the table is an image).

Smoke test (2 tables, 1 epoch):
  python scripts/14_train_patch_vlm.py --model HuggingFaceTB/SmolVLM-500M-Instruct \
      --max_train 2 --max_eval 2 --epochs 1 --bs 2 --grad_accum 1 --no_grad_ckpt \
      --eval_bs 1 --save_every 50 --log_every 1 --out /kaggle/working/out/smoke_vlm

Full Phase G job (j48):
  python scripts/14_train_patch_vlm.py --model HuggingFaceTB/SmolVLM-500M-Instruct \
      --seed 0 --epochs 2 --bs 2 --grad_accum 8 --lr 2e-4 --rank 16 \
      --eval_bs 8 --save_every 200 --log_every 25 \
      --out /kaggle/working/out/j48_vlm_finetune
"""
import argparse, glob, json, math, os, random, re, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tatqa_utils import make_train_target, finalize_prediction, keep_uid

HEAD = ("Answer the question using the table image and the text. Give the answer; "
        "after '|' give the scale if there is one.\n")
EOS_MARK = "<end_of_utterance>"
# LoRA only on the LM blocks (never the SigLIP vision tower or connector).
VLM_LORA_TARGET = (r".*text_model\.layers\.\d+\.(self_attn\."
                   r"(q_proj|k_proj|v_proj|o_proj)|mlp\."
                   r"(gate_proj|up_proj|down_proj))$")


# ---------------------------------------------------------------- data
def ans_to_text(ans, scale):
    a = " ; ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
    return a + (f" | {scale}" if scale else "")


def load_examples(split, use_par, max_docs=0, train_mode=False, calc=True,
                  train_frac=1.0):
    """Same filtering/order as 04_baseline_text.py + 07_train_docgraph.py."""
    files = sorted(glob.glob(f"data/rendered/{split}/*.json"))
    if max_docs:
        files = files[:max_docs]
    out = []
    for f in files:
        with open(f) as fh:
            m = json.load(fh)
        if train_mode and not keep_uid(m.get("uid", ""), train_frac):
            continue
        par = "\n".join(m.get("paragraphs", [])) if use_par else ""
        img = f[:-5] + ".png"
        for q in m["questions"]:
            gold = ans_to_text(q["answer"], q.get("scale"))
            target = gold
            if calc and q["answer_type"] == "arithmetic":
                t = make_train_target(q)
                if t is None and train_mode:
                    continue                     # unverifiable derivation: train skip only
                if t is not None:
                    target = t
            out.append(dict(uid=m["uid"], qid=q["uid"], img=img, par=par,
                            question=q["question"], target=target, gold=gold,
                            type=q["answer_type"]))
    return out


def vlm_text(ex, use_par=True):
    """Exact prompt text (identical content to 17_phasej_7b.py zero-shot VLM)."""
    text = HEAD
    if use_par and ex.get("par"):
        text += "Text:\n" + ex["par"] + "\n"
    text += f"Question: {ex['question']}\nAnswer:"
    return text


def chat_prompt(processor, text):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True,
                                         tokenize=False)


def load_processor(model_name, image_size=512):
    """SmolVLM processor with 512 px images and no image splitting (64 visual
    tokens per table, verified against transformers 5.27.1)."""
    from transformers import AutoProcessor
    try:
        p = AutoProcessor.from_pretrained(
            model_name, size={"longest_edge": image_size},
            max_image_size={"longest_edge": image_size})
    except TypeError:
        p = AutoProcessor.from_pretrained(model_name)
        ip = p.image_processor
        try:
            from transformers.image_utils import SizeDict
            ip.size = SizeDict(longest_edge=image_size)
            ip.max_image_size = SizeDict(longest_edge=image_size)
        except Exception:
            ip.size = {"longest_edge": image_size}
            ip.max_image_size = {"longest_edge": image_size}
    p.image_processor.do_image_splitting = False
    tok = p.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return p


def open_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def load_vlm_model(model_name, dtype, torch):
    import transformers
    cls = getattr(transformers, "AutoModelForImageTextToText", None)
    if cls is None:
        cls = getattr(transformers, "AutoModelForVision2Seq", None)
    if cls is None:
        from transformers import Idefics3ForConditionalGeneration as cls
    try:
        return cls.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        return cls.from_pretrained(model_name, torch_dtype=dtype)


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


# ---------------------------------------------------------------- trainer
def dtype_from_name(torch, name):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--max_train", type=int, default=0, help="max TABLES for training, 0 = all")
    ap.add_argument("--max_eval", type=int, default=0, help="max TABLES for evaluation, 0 = all")
    ap.add_argument("--no_paragraphs", action="store_true")
    ap.add_argument("--no_calc", action="store_true",
                    help="arithmetic: answer directly (no formula)")
    ap.add_argument("--image_size", type=int, default=512,
                    help="longest edge for rendered table images (fixed 512 in the pre-registration)")
    ap.add_argument("--seed", type=int, default=0, help="model init / dropout / data order")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--out", default="checkpoints/patch_vlm")
    ap.add_argument("--adapter", default="", help="saved LoRA adapter folder (eval_only / init)")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing train_state.pt")
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=25)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required. On Kaggle set Accelerator = GPU T4 x2.")
    dev = "cuda"
    dtype = dtype_from_name(torch, a.dtype)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "args.json"), "w") as fh:
        json.dump(vars(a), fh, indent=1)

    processor = load_processor(a.model, a.image_size)
    tok = processor.tokenizer
    pad = tok.pad_token_id
    eos = tok.eos_token_id

    model = load_vlm_model(a.model, dtype, torch).to(dev)
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
        task_type="CAUSAL_LM", target_modules=VLM_LORA_TARGET))
    for p in model.parameters():                 # LoRA weights in fp32 for stable mixed training
        if p.requires_grad:
            p.data = p.data.float()
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable_names or not all("text_model.layers" in n for n in trainable_names):
        sys.exit("ERROR: LoRA matched outside the text model layers; aborting")
    if any(("vision_model" in n or "connector" in n) for n in trainable_names):
        sys.exit("ERROR: vision tower/connector is trainable; aborting")
    model.print_trainable_parameters()
    n_lora = sum(1 for n in trainable_names if n.endswith("lora_A.weight"))
    print(f"LoRA modules: {n_lora} text-layer projections | image_size={a.image_size} | dtype={a.dtype}",
          flush=True)

    def load_adapter(path):
        sd_path = os.path.join(path, "adapter_model.safetensors")
        if not os.path.isfile(sd_path):
            sys.exit(f"ERROR: missing {sd_path}")
        set_peft_model_state_dict(model, load_file(sd_path))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print("loaded adapter from", path, flush=True)

    use_par = not a.no_paragraphs
    train = [] if a.eval_only else load_examples(
        a.train_split, use_par, a.max_train, train_mode=True,
        calc=not a.no_calc, train_frac=a.train_frac)
    evald = load_examples(a.eval_split, use_par, a.max_eval, train_mode=False,
                          calc=not a.no_calc)
    train = [e for e in train if os.path.isfile(e["img"])]
    evald = [e for e in evald if os.path.isfile(e["img"])]
    if not evald:
        sys.exit("ERROR: no eval examples (render data first: 02_render_tables.py).")
    if not a.eval_only and not train:
        sys.exit("ERROR: no training examples (render data first: 02_render_tables.py).")
    print(f"train tables: {len(set(e['uid'] for e in train))} | "
          f"train questions: {len(train)} | eval tables: {len(set(e['uid'] for e in evald))} | "
          f"eval questions: {len(evald)} | paragraphs: {use_par} | image {a.image_size}px",
          flush=True)

    last_dir = os.path.join(a.out, "last")
    state_path = os.path.join(a.out, "train_state.pt")
    can_resume = (not a.eval_only and not a.fresh and os.path.exists(state_path)
                  and os.path.isfile(os.path.join(last_dir, "adapter_model.safetensors")))
    if a.eval_only:
        adir = a.adapter or (last_dir if os.path.isdir(last_dir) else a.out)
        load_adapter(adir)
    elif a.adapter:
        load_adapter(a.adapter)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    epochs = 0 if a.eval_only else a.epochs
    total = epochs * math.ceil(len(train) / (a.bs * a.grad_accum)) if train else 0
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")

    start_ep, start_pos, step = 0, 0, 0
    if can_resume:
        load_adapter(last_dir)
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_ep, start_pos, step = st["epoch"], st["pos"], st["step"]
        print(f"RESUMED at step {step} (epoch {start_ep + 1}, example {start_pos})", flush=True)

    def save_state(ep, pos, stp):
        model.save_pretrained(last_dir)
        tmp = state_path + ".tmp"
        torch.save({"epoch": ep, "pos": pos, "step": stp,
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, tmp)
        os.replace(tmp, state_path)

    def move_inputs(inputs):
        out = {}
        for k in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask"):
            if k not in inputs:
                continue
            v = inputs[k]
            if torch.is_tensor(v):
                if v.is_floating_point():
                    v = v.to(dev, dtype=dtype)
                else:
                    v = v.to(dev)
            out[k] = v
        return out

    checked_suffix = False

    def train_inputs(exs):
        nonlocal checked_suffix
        imgs = [open_image(e["img"]) for e in exs]
        prompts = [chat_prompt(processor, vlm_text(e, use_par)) for e in exs]
        fulls = [p + " " + e["target"] + EOS_MARK for p, e in zip(prompts, exs)]
        tok.padding_side = "right"
        inp = processor(text=fulls, images=imgs, padding=True, return_tensors="pt")
        ids, att = inp["input_ids"], inp["attention_mask"]
        labels = torch.full_like(ids, -100)
        for k, e in enumerate(exs):
            tids = tok(" " + e["target"], add_special_tokens=False).input_ids + [eos]
            n = int(att[k].sum().item())
            if n < len(tids):
                sys.exit("ERROR: full sequence shorter than target")
            got = ids[k, n - len(tids):n].tolist()
            if got != tids:
                sys.exit(f"ERROR: target suffix mismatch\n got {got}\n want {tids}")
            labels[k, n - len(tids):n] = torch.tensor(tids, dtype=torch.long)
        if not checked_suffix:
            print("target suffix verified for the first batch", flush=True)
        checked_suffix = True
        out = move_inputs(inp)
        out["labels"] = labels.to(dev)
        return out

    # ---- training
    if not a.eval_only:
        model.config.use_cache = False
        model.train()
        micro, t0, run, run_n = 0, time.time(), 0.0, 0
        for ep in range(start_ep, epochs):
            order = list(range(len(train)))
            random.Random(1000 * a.seed + 1234 + ep).shuffle(order)
            first = start_pos if ep == start_ep else 0
            for i in range(first, len(order), a.bs):
                exs = [train[j] for j in order[i:i + a.bs]]
                inp = train_inputs(exs)
                with torch.autocast("cuda", dtype=dtype):
                    out = model(**inp)
                    loss = out.loss / a.grad_accum
                scaler.scale(loss).backward()
                run += float(out.loss.detach().item())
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
                        print(f"ep {ep+1} step {step}/{total} loss {run/n:.4f} "
                              f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s",
                              flush=True)
                        run = 0.0
                        run_n = 0
                    if step % a.save_every == 0:
                        save_state(ep, i + a.bs, step)
                        print(f"checkpoint saved at step {step}", flush=True)
            model.save_pretrained(a.out)
            save_state(ep + 1, 0, step)
            print(f"saved adapter after epoch {ep+1} -> {a.out}", flush=True)
        if os.path.isdir(last_dir):
            model.save_pretrained(a.out)

    # ---- evaluation (greedy, left padded)
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"
    raw_preds = [""] * len(evald)
    te = time.time()
    with torch.no_grad():
        for i in range(0, len(evald), a.eval_bs):
            chunk = evald[i:i + a.eval_bs]
            imgs = [open_image(e["img"]) for e in chunk]
            prompts = [chat_prompt(processor, vlm_text(e, use_par)) for e in chunk]
            tok.padding_side = "left"
            inp = processor(text=prompts, images=imgs, padding=True, return_tensors="pt")
            inp = move_inputs(inp)
            with torch.autocast("cuda", dtype=dtype):
                out = model.generate(**inp, max_new_tokens=a.max_new_tokens,
                                     do_sample=False, pad_token_id=pad,
                                     eos_token_id=eos)
            L = inp["input_ids"].shape[1]
            gen = out[:, L:]
            texts = processor.batch_decode(gen, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)
            for k, t in enumerate(texts):
                raw_preds[i + k] = t.strip()
            print(f"eval {min(i + a.eval_bs, len(evald))}/{len(evald)}  "
                  f"{time.time() - te:.0f}s", flush=True)

    preds = [finalize_prediction(p) for p in raw_preds]
    by = defaultdict(list)
    for e, p in zip(evald, preds):
        by[e["type"]].append(score(p, e["gold"]))
        by["ALL"].append(score(p, e["gold"]))
    print(f"\n=== Patch-VLM ({a.model}) | eval on {a.eval_split} ===")
    res = {}
    for k in ["ALL", "span", "multi-span", "arithmetic", "count"]:
        if by[k]:
            em = 100 * sum(x[0] for x in by[k]) / len(by[k])
            f1 = 100 * sum(x[1] for x in by[k]) / len(by[k])
            res[k] = dict(n=len(by[k]), EM=round(em, 2), F1=round(f1, 2))
            print(f"{k:11s} n={len(by[k]):5d}  EM {em:5.1f}  F1 {f1:5.1f}")
    out_path = os.path.join(a.out, f"eval_{a.eval_split}.json")
    with open(out_path, "w") as fh:
        json.dump({"args": vars(a), "results": res,
                   "samples": [dict(uid=e["qid"], q=e["question"], gold=e["gold"],
                                    raw=r, pred=p)
                               for e, r, p in zip(evald, raw_preds, preds)]},
                  fh, indent=1)
    print("saved:", out_path)


if __name__ == "__main__":
    main()
