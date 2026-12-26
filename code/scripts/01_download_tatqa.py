"""Step 1/2: download TAT-QA and look at one sample.
Run: python scripts/01_download_tatqa.py
If a download fails (no internet / URL changed), get the files manually from
https://github.com/NExTplusplus/TAT-QA (folder dataset_raw) and put them in data/.
"""
import json, os, urllib.request

BASE = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/"
FILES = ["tatqa_dataset_train.json", "tatqa_dataset_dev.json", "tatqa_dataset_test_gold.json"]
os.makedirs("data", exist_ok=True)

for f in FILES:
    path = os.path.join("data", f)
    if not os.path.exists(path):
        print("Downloading", f)
        try:
            urllib.request.urlretrieve(BASE + f, path)
        except Exception as e:
            print(f"  FAILED: {e}\n  -> download it manually and place it in data/")
            continue
    with open(path) as fh:
        d = json.load(fh)
    n_q = sum(len(x["questions"]) for x in d)
    print(f"  {f}: {len(d)} tables/docs, {n_q} questions")

# Peek at one training sample
p = os.path.join("data", FILES[0])
if os.path.exists(p):
    d = json.load(open(p))
    s = d[0]
    print("\n--- Sample table (first 4 rows) ---")
    for row in s["table"]["table"][:4]:
        print(row)
    q = s["questions"][0]
    print("\nQuestion:", q["question"])
    print("Answer  :", q["answer"], "| type:", q["answer_type"], "| scale:", q.get("scale"))
    print("Derivation:", q.get("derivation"))
