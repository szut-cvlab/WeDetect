# Copyright (c) Tencent Inc. All rights reserved.
"""训练内评测：与 eval/eval_ovd.py 同口径。"""
import os.path as osp
import tempfile
from collections import OrderedDict

from mmdet.datasets.api_wrappers import COCOeval
from mmdet.evaluation.metrics.coco_metric import CocoMetric
from mmdet.registry import METRICS
from mmengine.fileio import load
from mmengine.logging import MMLogger

from eval.eval_ovd import BINS, IOU_THRS, MAX_DETS, extend_with_ignore
from eval.ovd_diag import compute_diagnostics, normalize_fields


@METRICS.register_module()
class OvdCocoMetric(CocoMetric):
    """按需出 AP/AP50/AR50、micro、OA、f/r/c；默认 AP/AP50/AR50。"""

    default_prefix = 'ovd'

    def __init__(self, *args, ignore=False, fields=None, freq_json=None,
                 **kwargs):
        self.ignore = ignore
        self.fields = normalize_fields(fields)
        self.freq_json = freq_json
        self._ignore_injected = False
        kwargs['metric'] = 'bbox'
        kwargs['proposal_nums'] = MAX_DETS
        kwargs['iou_thrs'] = IOU_THRS
        super().__init__(*args, **kwargs)

    def compute_metrics(self, results: list) -> dict:
        logger = MMLogger.get_current_instance()
        gts, preds = zip(*results)

        tmp_dir = None
        if self.outfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            outfile_prefix = self.outfile_prefix

        if self._coco_api is None:
            logger.info('Converting ground truth to coco format...')
            coco_json_path = self.gt_to_coco_json(
                gt_dicts=gts, outfile_prefix=outfile_prefix)
            from mmdet.datasets.api_wrappers import COCO
            self._coco_api = COCO(coco_json_path)

        # label -> category_id 按 dataset classes 顺序（VisDrone/MOBDrone 的
        # category id 非排序，不能用 sorted(cats)）
        if self.cat_ids is None:
            self.cat_ids = self._coco_api.get_cat_ids(
                cat_names=self.dataset_meta['classes'])
        self.img_ids = self._coco_api.get_img_ids()

        if self.ignore and not self._ignore_injected:
            n_inj = extend_with_ignore(self._coco_api)
            logger.info(f'Injected {n_inj} ignore pseudo-GTs (iscrowd=1).')
            self._ignore_injected = True

        result_files = self.results2json(preds, outfile_prefix)
        if self.format_only:
            logger.info(f'results are saved in {osp.dirname(outfile_prefix)}')
            return OrderedDict()

        try:
            predictions = load(result_files['bbox'])
            coco_dt = self._coco_api.loadRes(predictions)
        except IndexError:
            logger.error('The testing results of the whole dataset is empty.')
            return OrderedDict()

        need_main = any(f in self.fields
                        for f in ('AP', 'AP50', 'AR50', 'micro', 'frc'))
        coco_eval = None
        if need_main:
            coco_eval = COCOeval(self._coco_api, coco_dt, 'bbox')
            coco_eval.params.catIds = self.cat_ids
            coco_eval.params.imgIds = self.img_ids
            coco_eval.params.maxDets = list(MAX_DETS)
            coco_eval.params.iouThrs = IOU_THRS
            coco_eval.params.areaRng = [[lo, hi] for _, lo, hi in BINS]
            coco_eval.params.areaRngLbl = [name for name, _, _ in BINS]
            coco_eval.evaluate()
            coco_eval.accumulate()

        eval_results, _ = compute_diagnostics(
            self._coco_api, predictions, self.cat_ids, self.fields,
            self.freq_json, coco_eval=coco_eval)
        eval_results = OrderedDict(eval_results)

        for fam in ('AP', 'AP50', 'AR50'):
            if fam in self.fields:
                vals = [eval_results[f'{fam}_{name}'] for name, _, _ in BINS]
                logger.info(f'OVD {fam} (all/tiny/small/medium/large): '
                            + ' '.join(f'{v:.3f}' for v in vals))
        for key in ('MICRO', 'OA', 'AP_rare', 'AP_common', 'AP_frequent'):
            if key in eval_results:
                logger.info(f'OVD {key}: {eval_results[key]:.3f}')
        return eval_results
