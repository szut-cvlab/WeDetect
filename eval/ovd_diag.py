"""OVD 评测指标的唯一实现：按需计算 AP/AP50/AR50、micro recall、OA、f/r/c。

fields 可传列表或逗号分隔字符串，取值 AP / AP50 / AR50 / micro / oa / frc。
未选中的字段不计算；oa 需要额外跑一遍 class-agnostic COCOeval。
"""
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BINS = [("all", 0.0, 1e10),
        ("tiny", 0.0, 16.0 ** 2),
        ("small", 16.0 ** 2, 32.0 ** 2),
        ("medium", 32.0 ** 2, 64.0 ** 2),
        ("large", 64.0 ** 2, 1e10)]
IOU_THRS = np.linspace(0.5, 0.95, 10, endpoint=True)
MAX_DETS = [500]
FIELDS = ("AP", "AP50", "AR50", "micro", "oa", "frc")
BUCKETS = ("rare", "common", "frequent")
FREQ_JSON = str(Path(__file__).resolve().parent.parent /
                "data/coco_anno/ovd_freq_bucket.json")


def normalize_fields(fields):
    if fields is None:
        return ("AP", "AP50", "AR50")
    if isinstance(fields, str):
        fields = [f.strip() for f in fields.split(",") if f.strip()]
    lookup = {f.lower(): f for f in FIELDS}
    out = []
    for f in fields:
        key = lookup.get(str(f).strip().lower())
        if key is None:
            raise ValueError(f"未知评测字段 {f}，可选 {list(FIELDS)}")
        if key not in out:
            out.append(key)
    return tuple(out)


def load_freq_map(path=None):
    with open(path or FREQ_JSON) as f:
        return json.load(f)["by_id"]


def _mean_valid(x):
    x = np.asarray(x)
    x = x[x > -1]
    return float(x.mean()) if x.size else float("nan")


def make_eval(coco, dets, cat_ids, eval_cls=COCOeval, iou_thrs=None, bins=None):
    iou_thrs = IOU_THRS if iou_thrs is None else iou_thrs
    bins = BINS if bins is None else bins
    if not dets:
        first_img = min(coco.getImgIds())
        dets = [dict(image_id=first_img, category_id=cat_ids[0],
                     bbox=[0, 0, 1, 1], score=0.0)]
    e = eval_cls(coco, coco.loadRes(dets), "bbox")
    e.params.catIds = list(cat_ids)
    e.params.imgIds = sorted(coco.getImgIds())
    e.params.maxDets = list(MAX_DETS)
    e.params.iouThrs = iou_thrs
    e.params.areaRng = [[lo, hi] for _, lo, hi in bins]
    e.params.areaRngLbl = [name for name, _, _ in bins]
    e.evaluate()
    e.accumulate()
    return e


def _micro_from_eval(e):
    total = matched = 0
    for x in e.evalImgs:
        if (x is None or list(x.get("aRng", [])) != [BINS[0][1], BINS[0][2]]
                or x.get("maxDet") != MAX_DETS[-1]):
            continue
        gt = np.asarray(x["gtIds"])
        valid = gt[~np.asarray(x["gtIgnore"], dtype=bool)]
        matches = np.asarray(x["dtMatches"][0])
        hits = set(matches[matches > 0].tolist())
        total += len(valid)
        matched += sum(g in hits for g in valid)
    return matched / total if total else float("nan")


def _frc(precision, cat_ids, freq):
    idx = {b: [] for b in BUCKETS}
    for i, cid in enumerate(cat_ids):
        bucket = freq.get(str(cid))
        if bucket in idx:
            idx[bucket].append(i)
    out = {}
    for bucket in BUCKETS:
        ids = idx[bucket]
        out["AP_" + bucket] = (
            _mean_valid(precision[:, :, ids, 0, 0]) if ids else float("nan"))
    return out


def _oa(coco, dets, eval_cls=COCOeval):
    gt = COCO()
    gt.dataset = {
        "images": list(coco.imgs.values()),
        "annotations": [dict(a, category_id=1) for a in coco.anns.values()],
        "categories": [{"id": 1, "name": "object"}]}
    gt.createIndex()
    collapsed = [dict(d, category_id=1) for d in dets]
    return _micro_from_eval(make_eval(gt, collapsed, [1], eval_cls,
                                      np.array([0.5]), [BINS[0]]))


def compute_diagnostics(coco, dets, cat_ids, fields=None, freq_json=None,
                        coco_eval=None, eval_cls=COCOeval):
    """返回 (结果字典, 主 COCOeval)；主 eval 可复用外层已跑好的对象。"""
    fields = normalize_fields(fields)
    need_main = any(f in fields for f in ("AP", "AP50", "AR50", "micro", "frc"))
    if need_main and coco_eval is None:
        coco_eval = make_eval(coco, dets, cat_ids, eval_cls)

    out = {}
    if need_main:
        precision = coco_eval.eval["precision"]
        recall = coco_eval.eval["recall"]
        for i, (name, _, _) in enumerate(BINS):
            if "AP" in fields:
                out[f"AP_{name}"] = _mean_valid(precision[:, :, :, i, 0])
            if "AP50" in fields:
                out[f"AP50_{name}"] = _mean_valid(precision[0, :, :, i, 0])
            if "AR50" in fields:
                out[f"AR50_{name}"] = _mean_valid(recall[0, :, i, 0])
        if "micro" in fields:
            out["MICRO"] = _micro_from_eval(coco_eval)
        if "frc" in fields:
            out.update(_frc(precision, cat_ids, load_freq_map(freq_json)))
    if "oa" in fields:
        out["OA"] = _oa(coco, dets, eval_cls)
    return out, coco_eval
