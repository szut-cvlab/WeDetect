#!/usr/bin/env python
"""切图推理评测 ovd_val：原图按协议切 1280 块推理，框平移回原图汇总，直接打印定案指标。

一条命令跑完（跑别的权重就加 --checkpoint，跑别的考卷就加 --config）：

    CUDA_VISIBLE_DEVICES=2 .venv/bin/python eval/infer_tiled.py

块规则与 data_prep/slice_coco.py 的 edge_blocks 完全一致（notes/2026-11-04 §切图）：
每条边独立判断，边长 ≤1600 整边保留、>1600 按 n=ceil(边/1280)、步长 (边-1280)/(n-1)
均匀切，切的边恒 1280、末块贴边，只看宽高不看目标。tile 不落盘、内存裁块；
GT 用原图 json，面积分档与整图推理同一把尺子，结果可直接对比。

跨块去重是 SAHI / Amazon tiled inference 的通行规则：块内框平移回原图，同类
IoU>MERGE_NMS_IOU 视为同一目标、按分数留最高的一份，再截 top-MAX_PER_IMG。
全程 fp32（整图基线也是 fp32，这里只变推理方式一个变量）；每块都 letterbox 到
1280×1280，故可成批前向，批大小 BATCH_SIZE，显存不够自动折半并沿用。
tile 级原始检出边跑边写 work_dirs/tiled/<配置名>_<权重名>_raw.pkl：中断后重跑同一条
命令自动跳过已完成的图（要强制重推就删这个文件）；raw 已齐时重跑就只是重算合并与指标。
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mmdet.utils import register_all_modules  # noqa: E402

register_all_modules()
import wedetect  # noqa: E402,F401
from mmcv.transforms import LoadImageFromFile  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.dataset import Compose  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmdet.apis import init_detector  # noqa: E402
from mmdet.registry import DATASETS, TRANSFORMS  # noqa: E402

TILE = 1280                 # 块边长
LONG_SIDE = 1600            # 起切阈值，与 data_prep/slice_coco.py 一致：<=1600 整边保留
MERGE_NMS_IOU = 0.5         # 跨块去重阈值；SAHI 默认 0.1，这里重叠带宽达 640px 偏激进
MAX_PER_IMG = 500           # 定案 maxDets
BATCH_SIZE = 16             # OOM 时自动折半重试；bs8 实测只占 5.1/16.4 GB
SAVE_EVERY = 200            # 每多少图落一次原始检出
DEVICE = "cuda:0"           # 具体哪张卡用 CUDA_VISIBLE_DEVICES 选
DEFAULT_CONFIG = "config/wedetect_tiny_ovd_finetune.py"
DEFAULT_CKPT = "work_dirs/wedetect_tiny_ovd_finetune/epoch_12.pth"


@TRANSFORMS.register_module()
class TileLoadFromFile(LoadImageFromFile):
    """按 results['tile_box'] 裁块，ori/img_shape 改写成块尺寸。

    继承是为了与 test.py 完全相同的解码参数与色彩顺序；ori_shape 改成块尺寸后，
    resize/letterbox 的 scale_factor 全是块内相对量，头部 rescale 还原到块坐标，
    平移回原图由本脚本负责。同图多块会重复解码，故按路径缓存整图（每图开始 clear）。
    """

    cache = {}

    def transform(self, results):
        path = results["img_path"]
        full = self.cache.get(path)
        if full is None:
            results = super().transform(results)
            full = self.cache[path] = results["img"]
        x0, y0, x1, y1 = results["tile_box"]
        img = np.ascontiguousarray(full[y0:y1, x0:x1])
        results["img"] = img
        results["ori_shape"] = img.shape[:2]
        results["img_shape"] = img.shape[:2]
        return results


def edge_blocks(length, tile=TILE, long_side=LONG_SIDE):
    """一条边的 (起点, 尺寸)，与 data_prep/slice_coco.py 的 edge_blocks 同规则。

    边长 <=long_side 整边一块（尺寸取原边长，不补边）；否则 n=ceil(边/tile)、
    步长 (边-tile)/(n-1) 均匀滑窗，块恒 tile 宽、末块正好贴到 边-tile。
    """
    if length <= long_side:
        return [(0, length)]
    n = -(-length // tile)                           # ceil
    step = (length - tile) / (n - 1)
    return [(int(round(i * step)), tile) for i in range(n)]


def tile_boxes(width, height, tile=TILE, long_side=LONG_SIDE):
    """行优先块列表 (x0, y0, x1, y1)，原图坐标，覆盖完整无洞。"""
    return [(x, y, x + tw, y + th)
            for y, th in edge_blocks(height, tile, long_side)
            for x, tw in edge_blocks(width, tile, long_side)]


class Boxes:
    """xyxy / cls / score 三数组对齐的小容器。"""

    def __init__(self, xyxy, cls, score):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.cls = np.asarray(cls, np.int64).reshape(-1)
        self.score = np.asarray(score, np.float32).reshape(-1)

    def __len__(self):
        return len(self.score)

    def take(self, idx):
        idx = np.asarray(idx, np.int64)
        return Boxes(self.xyxy[idx], self.cls[idx], self.score[idx])

    def head(self, k):
        return self.take(np.arange(min(k, len(self))))

    def sort_desc(self):
        return self.take(self.score.argsort()[::-1])


def _iou(a, rest):
    if len(rest) == 0:
        return np.zeros(0)
    x1 = np.maximum(rest[:, 0], a[0])
    y1 = np.maximum(rest[:, 1], a[1])
    x2 = np.minimum(rest[:, 2], a[2])
    y2 = np.minimum(rest[:, 3], a[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1]) - inter)
    return inter / np.maximum(union, 1e-9)


def class_nms(boxes, iou_thr):
    """同类框按分数降序贪心抑制 IoU>thr 的重叠框，返回保留下标。"""
    keep = []
    for cls in np.unique(boxes.cls):
        idx = np.where(boxes.cls == cls)[0]
        order = idx[np.lexsort((idx, boxes.score[idx]))[::-1]]
        alive = np.ones(len(order), bool)
        for i in range(len(order)):
            if not alive[i]:
                continue
            keep.append(int(order[i]))
            live = np.arange(i + 1, len(order))[alive[i + 1:]]
            if len(live) == 0:
                continue
            ov = _iou(boxes.xyxy[order[i]], boxes.xyxy[order[live]])
            alive[live[ov > iou_thr]] = False
    return sorted(keep)


def merge_tiles(per_tile, tiles, iou_thr=MERGE_NMS_IOU, max_per_img=MAX_PER_IMG):
    """块内框平移回原图 -> 按类 NMS 取高分 -> 截 top-k。

    per_tile: [(tile_idx, Boxes(块内坐标))]
    """
    xy, cl, sc = [], [], []
    for ti, bx in per_tile:
        if not len(bx):
            continue
        xy.append(bx.xyxy + np.array([*tiles[ti][:2], *tiles[ti][:2]], np.float32))
        cl.append(bx.cls)
        sc.append(bx.score)
    if not xy:
        return Boxes(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    out = Boxes(np.concatenate(xy), np.concatenate(cl), np.concatenate(sc))
    return out.take(class_nms(out, iou_thr)).sort_desc().head(max_per_img)


def build_pipeline(cfg):
    """整图 test_pipeline -> 切图版：LoadImageFromFile 换裁块版，去掉 LoadAnnotations。"""
    ops = []
    for op in cfg.test_pipeline:
        kind = op["type"] if isinstance(op, dict) else op
        if isinstance(kind, str) and kind.endswith("LoadImageFromFile"):
            ops.append(dict(type="TileLoadFromFile",
                            backend_args=op.get("backend_args", None)))
        elif isinstance(kind, str) and kind != "LoadAnnotations":
            ops.append(op)
    return Compose(ops)


def infer_image(model, pipeline, info, tiles, batch, device=DEVICE):
    """一图 tile 按 batch 成批前向，返回 [(tile_idx, 块内 xyxy, cls, score)]。"""
    TileLoadFromFile.cache.clear()          # 整图缓存只在同图内复用
    out = []
    for j in range(0, len(tiles), batch):
        packed = []
        for t in range(j, min(j + batch, len(tiles))):
            tile_info = {k: v for k, v in info.items() if k != "instances"}
            tile_info["tile_box"] = tiles[t]
            packed.append((t, pipeline(tile_info)))
        inputs = torch.stack([p["inputs"] for _, p in packed]).to(device)
        ds = [p["data_samples"] for _, p in packed]
        with torch.no_grad():               # 与整图基线同精度，只变推理方式
            outputs = model.test_step(dict(inputs=inputs, data_samples=ds))
        # 顺序必须与 packed 一致，错位会把 A 块的框平移到 B 块上，静默算错
        assert len(outputs) == len(packed)
        for (t, _), o in zip(packed, outputs):
            pi = o.pred_instances
            out.append((t, pi.bboxes.cpu().numpy(), pi.labels.cpu().numpy(),
                        pi.scores.float().cpu().numpy()))
    return out


def infer_backoff(model, pipeline, info, tiles, batch, device=DEVICE):
    """显存不够就折半重试并沿用。每块同为 1280x1280，占用与图大小无关，
    所以只会在第一张图试出来。返回 (tile 级检出, 生效批大小)。"""
    while True:
        try:
            return infer_image(model, pipeline, info, tiles, batch,
                               device), batch
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch <= 1:
                raise
            batch //= 2
            print(f"显存不足，批大小折半 -> {batch}", flush=True)


def run_inference(cfg, plan, raw_path, ckpt):
    """逐图切块推理；raw 已存在的图自动跳过（这就是续跑），返回 tile 级检出列表。"""
    done = {}
    if raw_path.exists():
        done = {int(e["img_id"]): e for e in pickle.load(open(raw_path, "rb"))}
        print(f"续跑：{raw_path} 已有 {len(done)} 图，跳过")
    todo = [p for p in plan if p[0] not in done]

    pipeline = build_pipeline(cfg)
    batch = BATCH_SIZE
    raw = list(done.values())
    t0 = time.time()
    if todo:
        model = init_detector(cfg, checkpoint=ckpt, device=DEVICE)
        model.eval()
    for n, (img_id, info, tiles) in enumerate(todo):
        per_tile, batch = infer_backoff(model, pipeline, info, tiles, batch)
        raw.append(dict(img_id=img_id, tiles=tiles, dets=per_tile))
        if (n + 1) % SAVE_EVERY == 0 or n + 1 == len(todo):
            pickle.dump(raw, open(raw_path, "wb"))
            print(f"[{time.time() - t0:6.0f}s] {n + 1}/{len(todo)} 图  批{batch}  "
                  f"本图 {len(tiles)} 块 {sum(len(d[1]) for d in per_tile)} 框  ETA "
                  f"{(len(todo) - n - 1) * (time.time() - t0) / (n + 1) / 60:.1f}min",
                  flush=True)
    return raw


def dump_merged(raw, out_path):
    """tile 级检出 -> 原图坐标合并去重 -> 与 DumpDetResults 同构的 pkl。"""
    outs, nbox = [], 0
    for entry in raw:
        per_tile = [(ti, Boxes(xy, cl, sc)) for ti, xy, cl, sc in entry["dets"]]
        boxes = merge_tiles(per_tile, [tuple(t) for t in entry["tiles"]])
        nbox += len(boxes)
        outs.append(dict(img_id=int(entry["img_id"]),
                         pred_instances=dict(bboxes=boxes.xyxy, labels=boxes.cls,
                                             scores=boxes.score)))
    pickle.dump(outs, open(out_path, "wb"))
    print(f"写出 {out_path}：{len(outs)} 图 {nbox} 框，"
          f"均值 {nbox / max(len(outs), 1):.1f} 框/图")
    return outs


def run_eval(out_path, cfg, n_img):
    """跑 eval/eval_ovd.py；ann 与 ignore 开关取自配置的 test_evaluator。"""
    ev = cfg.get("test_evaluator", {}) or {}
    ann = ev.get("ann_file")
    if not ann:
        print("test_evaluator 没有 ann_file，跳过算分")
        return
    n_ann = len(json.load(open(ann))["images"])
    if n_ann != n_img:
        print(f"警告：GT {n_ann} 图而检出 {n_img} 图，AP 会被漏检压低")
    cmd = [sys.executable, "eval/eval_ovd.py", "--pkl", str(out_path), "--ann", ann]
    if ev.get("fields"):
        cmd += ["--fields", ",".join(ev["fields"])]
    if ev.get("ignore"):
        cmd.append("--ignore")
    print("算分：" + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get("default_scope", "mmdet"))
    tiled = ROOT / "work_dirs/tiled"
    tiled.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.config).stem}_{Path(args.checkpoint).stem}"
    raw_path, out_path = tiled / f"{stem}_raw.pkl", tiled / f"{stem}.pkl"

    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    plan = []
    for i in range(len(dataset)):
        info = dataset.get_data_info(i)
        plan.append((int(info["img_id"]), info,
                     tile_boxes(int(info["width"]), int(info["height"]))))
    n_tile = sum(len(t) for _, _, t in plan)
    print(f"{len(plan)} 图 / {n_tile} 块，均值 {n_tile / max(len(plan), 1):.2f} 块/图；"
          f"GT {Path(cfg.test_evaluator.ann_file).name}")

    raw = run_inference(cfg, plan, raw_path, args.checkpoint)
    outs = dump_merged(raw, out_path)
    run_eval(out_path, cfg, len(outs))


if __name__ == "__main__":
    main()
