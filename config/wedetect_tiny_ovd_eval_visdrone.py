"""Tiny 域适配模型评测 VisDrone test-dev 考卷（1280 推理，10 类统一词表写法）。

单步评测：test.py 直接输出指标（OvdCocoMetric，ignore=True 处理类 0/11 区域）。
"""
_base_ = ["wedetect_tiny_ovd_finetune.py"]

import json

ANN = "/mnt/sda1/datasets/drone/coco/visdrone_testdev.json"
_cats = json.load(open(ANN))["categories"]
CLASSES = [c["name"] for c in _cats]  # 与 ann categories 同序，label->category_id 按此映射

model = dict(num_test_classes=len(CLASSES))

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="WeDetectKeepRatioResize", scale=(1280, 1280)),
    dict(
        type="WeDetectLetterResize",
        scale=(1280, 1280),
        allow_scale_up=False,
        pad_val=dict(img=114)),
    dict(type="LoadAnnotations", with_bbox=True, _scope_="mmdet"),
    dict(type="LoadText"),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape",
                   "scale_factor", "pad_param", "texts")),
]

test_dataset = dict(
    type="MultiModalDataset",
    dataset=dict(
        _delete_=True,
        type="WeCocoDataset",
        data_root="/mnt/sda1/datasets/drone",
        ann_file="coco/visdrone_testdev.json",
        data_prefix=dict(img=""),
        test_mode=True,
        batch_shapes_cfg=None,
        metainfo=dict(classes=CLASSES)),
    class_text_path="data/texts/visdrone_ovd_class_texts.json",
    pipeline=test_pipeline)

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=test_dataset)

test_evaluator = dict(type="OvdCocoMetric", ann_file=ANN, ignore=True)
