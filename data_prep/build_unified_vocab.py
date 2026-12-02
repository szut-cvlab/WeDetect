"""构建 COD + FOD 统一词表 -> vocab_merged.json（0-based，按名排序固定 id）。"""
import json

COCO_DIR = "/mnt/sda1/datasets/drone/coco"
SKYFIND = "/mnt/sda1/datasets/drone/SkyFind"

COD_RENAME = {"suv": "SUV", "tanker truck": "tank truck"}
FOD_RENAME = {"motor": "motorcycle"}
COD_CLASSES_FILE = f"{SKYFIND}/cod_uni_boxes_fodcoco_sam3_named_norm_all_classes.jsonl"
FOD_FILES = ["visdrone_trainval", "codrone", "dronevehicle", "hazydet", "atrumod",
             "mobdrone_train", "seadronessee"]

# 尾类归并表：drop 剔除，merge 并入上位类（1-4 框的类，见 notes/2026-11-07 §2.3）
TAIL = json.load(open(f"{COCO_DIR}/vocab_tail_map.json"))
DROP, MERGE = set(TAIL["drop"]), TAIL["merge"]


def resolve(n):
    """归并表可能成链（chaise -> lounge chaise -> lounge chair），落到不动点。"""
    seen = set()
    while n in MERGE:
        assert n not in seen, f"merge 表成环: {n}"
        seen.add(n)
        n = MERGE[n]
    return n


def collapse(names):
    return {resolve(n) for n in names if n not in DROP}


cod = collapse({COD_RENAME.get(n, n) for n in json.load(open(COD_CLASSES_FILE))})
fod = set()
for k in FOD_FILES:
    d = json.load(open(f"{COCO_DIR}/{k}.json"))
    fod |= {c["name"] for c in d["categories"]}
fod = collapse({FOD_RENAME.get(n, n) for n in fod})

vocab = sorted(cod | fod)
# 归并链的终点必须仍是词表里的类；中间名（如 lounge chaise）不算
bad = {resolve(v) for v in MERGE.values()} - set(vocab)
assert not bad, f"归并目标不在词表：{sorted(bad)}"
assert not ({resolve(v) for v in COD_RENAME.values()} - set(vocab)), \
    f"改名目标不在词表：{sorted({resolve(v) for v in COD_RENAME.values()} - set(vocab))}"
json.dump(vocab, open(f"{COCO_DIR}/vocab_merged.json", "w"), indent=1)
print(len(vocab), "classes ->", f"{COCO_DIR}/vocab_merged.json")
