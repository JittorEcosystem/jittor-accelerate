"""Common CV inputs preserve pixels, crop semantics and complete sample passes."""
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from cv_shared_input import crop_box, image_array, SharedBatches


def test_crop_aspect_is_drawn_in_log_space_and_fallback_preserves_ratio():
    class Scripted:
        def __init__(self, reject=False):
            self.calls=[]
            self.reject=reject
        def uniform(self, low, high):
            self.calls.append((low,high))
            return high if self.reject else (low+high)/2
        def randint(self, low, high):
            return 0
    rng=Scripted()
    crop_box(240,320,rng)
    assert rng.calls[:2]==[(.5,1.),(math.log(.75),math.log(4/3))]
    assert crop_box(60,600,Scripted(True))==(0,260,60,80)
    assert crop_box(600,60,Scripted(True))==(260,0,80,60)


def test_shared_crop_matches_native_pil_resize_and_is_repeatable(tmp_path):
    functional=pytest.importorskip('torchvision.transforms.functional')
    pixels=np.random.RandomState(7).randint(0,256,(251,347,3),dtype=np.uint8)
    filename=tmp_path/'pet.jpg';Image.fromarray(pixels).save(filename)
    key=(11,3);seed=42
    got=image_array(filename,key[1],key[0],seed)
    with Image.open(filename) as source:
        source=source.convert('RGB')
        box=crop_box(source.height,source.width,random.Random(f'{seed}:{key[0]}:{key[1]}'))
        expected=functional.to_tensor(functional.resized_crop(source,*box,[224,224])).numpy()
    np.testing.assert_allclose(got,expected,atol=6e-8,rtol=0)
    np.testing.assert_array_equal(got,image_array(filename,key[1],key[0],seed))
    assert not np.array_equal(got,image_array(filename,key[1],key[0]+1,seed))
    assert got.dtype==np.float32 and got.flags.c_contiguous and got.shape==(3,224,224)


def test_passes_cover_every_sample_and_epoch_reset_reproduces_worker_keys():
    batches=SharedBatches(19,8,2)
    first=list(batches)
    assert [len(x) for x in first]==[8,8,3,8,8,3]
    for pass_index in (0,1):
        assert sorted(i for batch in first for p,i in batch if p==pass_index)==list(range(19))
    batches.set_epoch(1)
    second=list(batches)
    replay=SharedBatches(19,8,2);replay.set_epoch(1)
    assert second==list(replay) and second!=first
