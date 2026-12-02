#!/usr/bin/env python
"""训练池切验证集：ovd.json -> ovd_train.json + ovd_val.json。

优先级：train 能学 > val 能测。
    1. 每类 train 至少留 max(MIN_TRAIN, ceil(语料图数/2))（语料 ≤20 图时留一半）；
       语料仅 1 图的类整张留 train。
    2. 语料 >RICH_N 的富类：val 按"每类 BOX_TARGET 框"用该类密度反算图数，
       硬上限 min(VAL_IMG_CAP_RICH, 语料/4)。
    3. 其余稀薄类：val 至多 VAL_IMG_CAP 图，至多语料 1/4，且不得让 train 低于第 1 条。
    4. 补张数 = want − 该类已在 val 的图数（稀有类常共用一图，不扣会把它在 train 抽干）。
    5. val 图数不足 TARGET_VAL 时，只从"所有类都是富类"的图里补，稀薄类训练图不动。
    6. 落盘前修复 + 断言：任何类 train ≥1 图；语料 ≥2 图的类 train 与 val 各 ≥1 图；
       组不跨 train/val。
分组键（同组不跨 train/val）：
    CODrone   文件名去 _frame_<n> 后缀 = 场景
    MOBDrone  文件名去 _<6位帧号> 后缀 = 视频流
    其余（近重复已上游 dHash 剔除）按图随机
seed 固定可复现。
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from collections import Counter
from pathlib import Path

COCO = Path("/mnt/sda1/datasets/drone/coco")
SRC = "ovd"
TARGET_VAL = 1200       # val 图数下限（配额已超过它时不补）
VAL_IMG_CAP = 3         # 稀薄类每类进 val 的图数上限
VAL_IMG_CAP_RICH = 120  # 富类每类进 val 的图数硬上限
BOX_TARGET = 100        # 富类每类 val 目标框数，按该类密度反算所需图数
MIN_TRAIN = 3           # 每类在 train 至少保留的图数（语料不足时留 1）
RICH_N = 100            # 语料 > 此值的类算富类
SEED = 0

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true", help="只算并打印诊断，不落盘")
ARGS = ap.parse_args()


def group_key(fn):
    """返回组键；None 表示该源按图随机。"""
    stem = Path(fn).stem
    if fn.startswith("CODrone/"):
        return re.sub(r"_frame_\d+$", "", stem)
    if fn.startswith("MOBDrone/"):
        return re.sub(r"_[0-9]{6}$", "", stem)
    return None


d = json.load(open(COCO / f"{SRC}.json"))
texts = json.load(open(COCO / f"{SRC}_class_texts.json"))

imgs = d["images"]
im_by_id = {im["id"]: im for im in imgs}
id2src = {im["id"]: im["file_name"].split("/")[0] for im in imgs}
cat_names = {c["id"]: c["name"] for c in d["categories"]}

# 分组：key = (源, 组键)；按图源的组键唯一
groups = defaultdict(list)
for im in imgs:
    k = group_key(im["file_name"])
    if k is None:
        k = f"solo:{im['file_name']}"
    groups[(im["file_name"].split("/")[0], k)].append(im["id"])
gsize = {g: len(v) for g, v in groups.items()}


rng = random.Random(SEED)
val_ids = set()

# ---- 1. 类覆盖配额：train 留底优先，val 每类至多 VAL_IMG_CAP 图 ----
cat_imgs = defaultdict(set)
cat_boxes = Counter()
for a in d["annotations"]:
    cat_imgs[a["category_id"]].add(a["image_id"])
    cat_boxes[a["category_id"]] += 1


def add_group(g):
    val_ids.update(groups[g])


for cid, cimgs in sorted(cat_imgs.items(), key=lambda x: len(x[1])):
    n = len(cimgs)
    if n < 2:
        continue                       # 仅 1 图的类留在 train
    # train 优先：n<=20 留一半，n>20 留 MIN_TRAIN 张
    keep = max(MIN_TRAIN, int(math.ceil(n / 2))) if n <= 20 else MIN_TRAIN
    # 稀薄类 val 上限 3 图；富类按"每类 BOX_TARGET 框"反算图数，硬上限为语料 1/4
    if n > RICH_N:
        cap = min(VAL_IMG_CAP_RICH, n // 4,
                  int(math.ceil(BOX_TARGET / (cat_boxes[cid] / n))))
    else:
        cap = VAL_IMG_CAP
    want = min(cap, max(1, n // 4), max(1, n - keep))
    need = max(0, want - len(cimgs & val_ids))   # 扣掉已被别的类拉走的
    if need == 0:
        continue
    solo = [i for i in cimgs
            if i not in val_ids and group_key(im_by_id[i]["file_name"]) is None]
    rng.shuffle(solo)
    for i in solo:
        if need == 0:
            break
        val_ids.add(i)
        need -= 1
    if need > 0:  # 不足则从分组源拉最小组，且不得把该类在 train 抽干
        gcands = defaultdict(set)
        for i in cimgs:
            k = group_key(im_by_id[i]["file_name"])
            if k is not None:
                gcands[(id2src[i], k)].add(i)
        for g in sorted(gcands, key=lambda g: (gsize[g], rng.random())):
            new = (gcands[g] - val_ids) & cimgs
            if not new:
                continue
            if n - len((cimgs & val_ids) | new) < 1:
                continue               # 拉这组会让 train 无图，换下一组
            add_group(g)
            need -= len(new)
            if need <= 0:
                break

# ---- 2. 把 val 补到 TARGET_VAL ----
# 填充只吃"全部类都是富类"的图像，稀薄类的训练图不动
sparse_cls = {c for c in cat_imgs if len(cat_imgs[c]) <= RICH_N}
img_has_sparse = set()
for c in sparse_cls:
    img_has_sparse |= cat_imgs[c]
src_total = Counter(id2src[i] for i in im_by_id)
val_src_now = Counter(id2src[i] for i in val_ids)
for src, total in sorted(src_total.items()):
    deficit = round(TARGET_VAL * total / len(imgs)) - val_src_now[src]
    if deficit <= 0:
        continue
    glist = [g for g in groups
             if g[0] == src and not (set(groups[g]) & (val_ids | img_has_sparse))]
    grouped = group_key(im_by_id[groups[glist[0]][0]]["file_name"]) is not None if glist else False
    if grouped:
        rng.shuffle(glist)
        got = 0
        while got < deficit and glist:
            g = glist.pop(rng.randrange(len(glist)))
            add_group(g)
            got += gsize[g]
    else:
        pool = [i for g in glist for i in groups[g] if i not in val_ids]
        val_ids.update(rng.sample(pool, min(deficit, len(pool))))

# ---- 修复：任何类都必须在 train 留有图（含被别的类配额连带抽走的 1 图类）----
for cid in sorted(cat_imgs, key=lambda c: len(cat_imgs[c])):
    cimgs = cat_imgs[cid]
    if cimgs - val_ids:
        continue
    for i in sorted(cimgs & val_ids):
        k = group_key(im_by_id[i]["file_name"])
        moved = set(groups[(id2src[i], k)]) if k is not None else {i}
        left_val = len(cimgs & val_ids) - len(moved & cimgs)
        if len(cimgs) >= 2 and left_val < 1:
            continue               # >=2 图的类要求 train 与 val 都有，换下一张
        val_ids -= moved
        break

# ---- 校验与落盘 ----
for g in groups:
    nv = len(set(groups[g]) & val_ids)
    assert nv == 0 or nv == gsize[g], f"组被拆散: {g}"

multi = [c for c in cat_imgs if len(cat_imgs[c]) >= 2]
no_val = [c for c in multi if not (cat_imgs[c] & val_ids)]
no_train = [c for c in cat_imgs if not (cat_imgs[c] - val_ids)]
assert not no_val, f">=2 图的类不应缺 val 覆盖: {[cat_names[c] for c in no_val]}"
assert not no_train, f"这些类 train 无图（无法学习）: {[cat_names[c] for c in no_train]}"
thin = sorted((len(cat_imgs[c] - val_ids) for c in multi))
print(f"train 侧每类图数：最小 {thin[0]}，中位 {thin[len(thin) // 2]}，"
      f"<=3 图的类 {sum(1 for c in multi if len(cat_imgs[c] - val_ids) <= 3)}")


def dump(subset, name):
    old2new = {im["id"]: i for i, im in enumerate(subset)}
    anns = [a for a in d["annotations"] if a["image_id"] in old2new]
    images = [{**im, "id": old2new[im["id"]]} for im in subset]
    anns = [{**a, "id": i, "image_id": old2new[a["image_id"]]}
            for i, a in enumerate(anns)]
    json.dump({"images": images, "annotations": anns, "categories": d["categories"]},
              open(COCO / f"{name}.json", "w"))
    json.dump(texts, open(COCO / f"{name}_class_texts.json", "w"), ensure_ascii=False)
    return len(images), len(anns)


subset_val = sorted((im for im in imgs if im["id"] in val_ids), key=lambda x: x["id"])
subset_train = sorted((im for im in imgs if im["id"] not in val_ids), key=lambda x: x["id"])
if ARGS.dry_run:
    cov = {c: (len(v & val_ids), len(v - val_ids)) for c, v in cat_imgs.items()}
    bad = sorted(cat_names[c] for c, (a, b) in cov.items()
                 if b == 0 or (len(cat_imgs[c]) >= 2 and a == 0))
    print(f"[覆盖] val 有图的类 {sum(1 for a, _ in cov.values() if a)} / "
          f"{len(cat_names)}；双向覆盖问题类：{bad or '无'}")
    vb = Counter()
    for a in d["annotations"]:
        if a["image_id"] in val_ids:
            vb[a["category_id"]] += 1
    vals = sorted(vb[c] for c in cat_imgs if len(cat_imgs[c]) >= 2)
    print(f"[val 框] 每类中位 {vals[len(vals) // 2]}，<10 框的类 "
          f"{sum(1 for x in vals if x < 10)} / {len(vals)}")
    rows = []
    for lbl, fn in [("rare", lambda k: k <= 10),
                    ("common", lambda k: 11 <= k <= 100),
                    ("frequent", lambda k: k > 100)]:
        ks = [c for c in cat_imgs if fn(len(cat_imgs[c]))]
        tr_med = sorted(len(cat_imgs[c] - val_ids) for c in ks)[len(ks) // 2]
        vbs = sorted(vb[c] for c in ks)
        rows.append(f"{lbl}: {len(ks)}类 val框 {sum(vb[c] for c in ks)}"
                    f" (每类最小{vbs[0]}/中位{vbs[len(vbs) // 2]})"
                    f" train图中位 {tr_med}")
    print("[桶] " + " | ".join(rows))
    for nm in ["street light", "snowboarder", "pillow", "basketball hoop",
               "skis", "mat", "snowmobile"]:
        cid = [k for k, v in cat_names.items() if v == nm][0]
        a, b = cov[cid]
        print(f"   {nm:<16} train {b} 图 / val {a} 图")
    print(f"[dry-run] 不写盘：train {len(subset_train)} 图 / val {len(subset_val)} 图")
    old_val = {im["file_name"] for im in
               json.load(open(COCO / f"{SRC}_val.json"))["images"]}
    new_val = {im["file_name"] for im in subset_val}
    print(f"[对比现划分] val 共 {len(new_val)}，其中与现有 val 相同 {len(new_val & old_val)}，"
          f"新进 val {len(new_val - old_val)}，退回 train {len(old_val - new_val)}")
    raise SystemExit(0)
ntr, atr = dump(subset_train, f"{SRC}_train")
nva, ava = dump(subset_val, f"{SRC}_val")

assert ntr + nva == len(imgs) and atr + ava == len(d["annotations"])
print(f"train {ntr} imgs / {atr} anns ; val {nva} imgs / {ava} anns (val {nva / len(imgs):.1%})")
print("val 分源:", dict(Counter(Path(im['file_name']).parts[0] for im in subset_val)))
vc = Counter(a["category_id"] for a in
             json.load(open(COCO / f"{SRC}_val.json"))["annotations"])
cov1 = sum(1 for v in vc.values() if v >= 1)
cov3 = sum(1 for v in vc.values() if v >= 3)
print(f"val 类覆盖: {cov1}/{len(cat_names)} 类 >=1 图, {cov3}/{len(cat_names)} 类 >=3 图; "
      f"未覆盖类 = 全语料仅 1 图的类")
