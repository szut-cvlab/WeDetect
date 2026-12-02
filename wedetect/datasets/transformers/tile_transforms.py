# Copyright (c) Tencent Inc. All rights reserved.
"""内存按需切图（§切图协议）：训练管线内对长边 >1280 的原图裁原生分辨率窗口，tile 不落盘。"""
import numpy as np
import torch
from mmcv.transforms import BaseTransform

from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import HorizontalBoxes


@TRANSFORMS.register_module()
class WeDetectTileCrop(BaseTransform):
    """按网格块规格裁一个原生窗口，标注协议原句实现：

    - 块固定 img_scale，块数 n = ceil(边长/s)，步长 stride = (边长-s)/(n-1)，
      末块贴边——本采样器覆盖所有块位置；边长 < s 时该维整段保留
    - 标注归属只看中心：中心落在块内就记这个块，框按块边界裁剪，
      裁完小于 min_size px 丢弃；中心在块外的目标整体移除
    - 窗口位置锚点采样：均匀抽一个 GT，窗口必含其中心
      （同图各目标等概率进窗，消除边缘饥饿）；无 GT 均匀取原点

    长边均 <= s 的图直接透传（DroneVehicle/ATR-UMOD 等）。
    """

    def __init__(self, img_scale: int = 1280, min_size: float = 4.0):
        self.img_scale = img_scale
        self.min_size = min_size

    def transform(self, results: dict) -> dict:
        img = results['img']
        h, w = img.shape[:2]
        s = self.img_scale
        win_w, win_h = min(s, w), min(s, h)
        if win_w == w and win_h == h:
            return results

        boxes = results['gt_bboxes']
        labels = results['gt_bboxes_labels']
        flags = results['gt_ignore_flags']
        n = len(boxes)

        if n:
            t = boxes.tensor.numpy().astype(np.float64)
            cx = (t[:, 0] + t[:, 2]) / 2
            cy = (t[:, 1] + t[:, 3]) / 2
            k = np.random.randint(n)
            lo_x = max(0, int(np.ceil(cx[k])) - win_w + 1)
            hi_x = min(int(cx[k]), w - win_w)
            lo_y = max(0, int(np.ceil(cy[k])) - win_h + 1)
            hi_y = min(int(cy[k]), h - win_h)
            ox = np.random.randint(lo_x, max(lo_x, hi_x) + 1)
            oy = np.random.randint(lo_y, max(lo_y, hi_y) + 1)
        else:
            ox = np.random.randint(0, w - win_w + 1)
            oy = np.random.randint(0, h - win_h + 1)
        ox = int(min(ox, w - win_w))
        oy = int(min(oy, h - win_h))

        if n:
            keep = ((cx >= ox) & (cx < ox + win_w) &
                    (cy >= oy) & (cy < oy + win_h))
            sel = np.nonzero(keep)[0]
            b = t[sel] - np.array([ox, oy, ox, oy])
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, win_w)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, win_h)
            ok = ((b[:, 2] - b[:, 0]) >= self.min_size) & \
                 ((b[:, 3] - b[:, 1]) >= self.min_size)
            sel, b = sel[ok], b[ok]

            results['gt_bboxes'] = HorizontalBoxes(
                torch.from_numpy(b.astype(np.float32)))
            results['gt_bboxes_labels'] = np.asarray(labels)[sel]
            results['gt_ignore_flags'] = np.asarray(flags)[sel]
            if 'instances' in results:
                src = results['instances']
                results['instances'] = [
                    {**src[int(i)], 'bbox': bb.copy(),
                     'bbox_label': int(np.asarray(labels)[int(i)])}
                    for i, bb in zip(sel, b)
                ]

        results['img'] = np.ascontiguousarray(
            img[oy:oy + win_h, ox:ox + win_w])
        results['img_shape'] = results['img'].shape[:2]
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(img_scale={self.img_scale}, '
                f'min_size={self.min_size})')
