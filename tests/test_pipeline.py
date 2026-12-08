"""Fast CPU smoke tests; no network download or pretrained weights required."""
from __future__ import annotations

import numpy as np
import torch

from roadsign.data import cap_per_class, track_split
from roadsign.model import RoadSignCNN
from roadsign.occluders import KINDS, apply_occlusion
from roadsign.train import PairedSigns, evaluate, make_loader, run_epoch


def test_dual_head_shapes():
    model = RoadSignCNN(43)
    sign, occlusion = model(torch.zeros((2, 3, 32, 32)))
    assert sign.shape == (2, 43)
    assert occlusion.shape == (2, 2)


def test_occluders_are_visible_and_deterministic():
    img = np.full((32, 32, 3), 160, dtype=np.uint8)
    for kind in KINDS:
        a = apply_occlusion(img, np.random.default_rng(7), kind)
        b = apply_occlusion(img, np.random.default_rng(7), kind)
        assert a.kind == kind
        assert 0.08 <= a.coverage <= 0.55
        assert np.array_equal(a.image, b.image)
        assert np.any(a.image != img)


def test_train_validation_tracks_do_not_overlap():
    classes = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    tracks = np.array([10, 10, 11, 11, 12, 12, 13, 13])
    a, b = track_split(classes, tracks, seed=2)
    assert len(a) > 0 and len(b) > 0
    assert not (set(tracks[a]) & set(tracks[b]))


def test_class_cap():
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    selected = cap_per_class(labels, np.arange(7), cap=2, seed=7)
    assert sum(labels[selected] == 0) == 2
    assert sum(labels[selected] == 1) == 2


def test_paired_dataset_labels():
    x = np.full((2, 32, 32, 3), 128, dtype=np.uint8)
    paired = PairedSigns(x, np.array([2, 3]), seed=30)
    assert len(paired) == 4
    assert [int(paired[k][2]) for k in range(4)] == [0, 1, 0, 1]
    assert [int(paired[k][1]) for k in range(4)] == [2, 2, 3, 3]


def test_train_and_metrics_smoke():
    torch.set_num_threads(2)
    x = np.full((4, 32, 32, 3), 120, dtype=np.uint8)
    labels = np.array([0, 1, 0, 1])
    loader = make_loader(x, labels, seed=4, batch_size=4, shuffle=False)
    net = RoadSignCNN(43)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
    stats = run_epoch(net, loader, torch.device("cpu"), optimizer)
    report = evaluate(net, loader, torch.device("cpu"))
    assert np.isfinite(stats["loss"])
    assert report["sample_count"] == 8
    assert 0 <= report["occlusion_precision"] <= 1
    assert 0 <= report["occlusion_recall"] <= 1
    assert 0 <= report["occlusion_f1"] <= 1
    assert len(report["occlusion_confusion_matrix"]) == 2
