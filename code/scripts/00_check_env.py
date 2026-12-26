"""Step 1: check that your environment is ready. Run: python scripts/00_check_env.py"""
import sys, importlib

print("Python:", sys.version.split()[0])

try:
    import torch
    print("Torch:", torch.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | {p.total_memory / 1e9:.1f} GB")
    else:
        print("GPU: NONE (switch runtime to GPU if you need one; CPU is fine for data/graph steps)")
except ImportError:
    print("Torch NOT installed")

for lib in ["transformers", "peft", "accelerate", "torch_geometric",
            "bitsandbytes", "PIL", "pandas", "yaml", "wandb"]:
    try:
        m = importlib.import_module(lib)
        print(f"OK   {lib} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"MISSING {lib}  ->  pip install {lib}   ({type(e).__name__})")
