"""训练中 val 走内存切图：原图切 1280 块推理、合并回原图算 §6 五字段。

GT 始终是原图 ovd_val.json，坐标与面积档都按原图；tile 不落盘。
只让 rank0 跑推理并广播指标，避免多卡重复。
"""
import json

import torch
import torch.distributed as dist
from mmengine.logging import MMLogger
from mmengine.registry import LOOPS
from mmengine.runner import ValLoop
from pycocotools.coco import COCO

from eval.ovd_diag import compute_diagnostics, normalize_fields


@LOOPS.register_module()
class OvdTiledValLoop(ValLoop):
    """用切图推理结果算 ovd_val 指标，替代整图 ValLoop 的 unwrap/evaluate。"""

    def __init__(self, runner, dataloader, evaluator, ann_file=None, fields=None,
                 freq_json=None, batch_size=16):
        super().__init__(runner, dataloader, evaluator)
        ev_cfg = getattr(runner, "cfg", {}).get("test_evaluator", {}) or {}
        self.ann_file = ann_file or ev_cfg.get("ann_file")
        self.fields = normalize_fields(fields or ev_cfg.get("fields"))
        self.freq_json = freq_json
        self.batch_size = batch_size

    def run(self):
        self.runner.call_hook("before_val")
        self.runner.call_hook("before_val_epoch")
        self.runner.model.eval()

        metrics = {}
        if self.runner.rank == 0:
            metrics = self._evaluate_tiled()
        if dist.is_initialized():
            obj = [metrics]
            dist.broadcast_object_list(obj, src=0)
            metrics = obj[0]

        self.runner.call_hook("after_val_epoch", metrics=metrics)
        self.runner.call_hook("after_val")
        return metrics

    def _evaluate_tiled(self):
        from eval.infer_tiled import (Boxes, build_pipeline, infer_backoff,
                                      merge_tiles, tile_boxes)

        logger = MMLogger.get_current_instance()
        model = self.runner.model.module if hasattr(self.runner.model, "module") \
            else self.runner.model
        model.eval()
        device = next(model.parameters()).device
        pipeline = build_pipeline(getattr(self.runner, "cfg", {}))
        dataset = self.dataloader.dataset
        plan = []
        for i in range(len(dataset)):
            info = dataset.get_data_info(i)
            plan.append((int(info["img_id"]), info,
                         tile_boxes(int(info["width"]), int(info["height"]))))

        ann = json.load(open(self.ann_file))
        cat_ids = [c["id"] for c in ann["categories"]]
        dets = []
        batch = self.batch_size
        for img_id, info, tiles in plan:
            per_tile, batch = infer_backoff(model, pipeline, info, tiles,
                                            batch, device)
            wrapped = [(ti, Boxes(xy, cl, sc)) for ti, xy, cl, sc in per_tile]
            boxes = merge_tiles(wrapped, [tuple(t) for t in tiles])
            for bbox, label, score in zip(boxes.xyxy, boxes.cls, boxes.score):
                x1, y1, x2, y2 = map(float, bbox)
                dets.append(dict(image_id=img_id,
                                 category_id=int(cat_ids[int(label)]),
                                 bbox=[x1, y1, x2 - x1, y2 - y1],
                                 score=float(score)))

        got, _ = compute_diagnostics(COCO(self.ann_file), dets, cat_ids,
                                     self.fields, self.freq_json)
        metrics = {"ovd/" + k: float(v) for k, v in got.items()}
        for fam in ("AP", "AP50"):
            if fam in self.fields:
                vals = [got[f"{fam}_{b}"] for b in
                        ("all", "tiny", "small", "medium", "large")]
                logger.info(f"OVD {fam} (all/tiny/small/medium/large): "
                            + " ".join(f"{v:.3f}" for v in vals))
        for key in ("MICRO", "OA", "AP_rare", "AP_common", "AP_frequent"):
            if key in got:
                logger.info(f"OVD {key}: {got[key]:.3f}")
        return metrics
