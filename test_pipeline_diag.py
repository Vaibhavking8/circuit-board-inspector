"""Diagnostic: calibrate on real samples and check detection."""
import sys, logging
logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, 'src')

import cv2, numpy as np, hashlib
from boardinspect.pipeline import inspect_one_with_ref, calibrate_reference
from boardinspect.models import Part, ReferenceSetup
from boardinspect.config import DEFAULT_CONFIG

ref = cv2.imread('data/samples/Reference_001.png')
h, w = ref.shape[:2]
_, enc = cv2.imencode('.png', ref)
content_hash = hashlib.sha256(enc.tobytes()).hexdigest()

parts = [
    Part(id='r1', name='R1', box=(0.255, 0.085, 0.090, 0.130)),
    Part(id='r2', name='R2', box=(0.455, 0.085, 0.090, 0.130)),
    Part(id='d1', name='D1', box=(0.715, 0.055, 0.085, 0.145)),
    Part(id='u1', name='U1', box=(0.370, 0.210, 0.205, 0.430)),
    Part(id='c3', name='C3', box=(0.595, 0.310, 0.070, 0.190)),
]
setup = ReferenceSetup(
    content_hash=content_hash, original_width=w, original_height=h,
    parts=parts, config_snapshot={},
)
name_map = {p.id: p.name for p in parts}

print('=== Calibrating at comparison resolution ===')
setup_cal = calibrate_reference(ref, setup, DEFAULT_CONFIG)
for pid, cal in setup_cal.calibration.items():
    print(f'  {name_map[pid]}: threshold={cal.threshold:.3f}  reliable={cal.reliable}')
    for sig, conds in cal.signal_stats.items():
        pm = conds['present'].mean
        am = conds['absent'].mean
        print(f'    {sig}: present={pm:.3f}  absent={am:.3f}  gap={pm-am:.3f}')

for fname, label in [
    ('Reference_001.png',    'Complete board'),
    ('Missing_001_C3.png',   'Missing C3'),
    ('Missing_001_U1.png',   'Missing U1'),
    ('Missing_001_R2_D1.png','Missing R2+D1'),
]:
    raw = open(f'data/samples/{fname}', 'rb').read()
    r = inspect_one_with_ref(setup_cal, ref, raw, 0.5, DEFAULT_CONFIG)
    print(f'\n=== {label} → {r.status.value} (align={r.alignment.strategy} q={r.alignment.quality:.3f}) ===')
    for pr in r.part_results:
        n = name_map.get(pr.part_id, pr.part_id)
        sigs = '  '.join(f'{k}={v:.3f}' for k,v in pr.signals.items())
        print(f'  {n:4s}: {pr.status.value:9s}  margin={pr.margin:+.3f}  {sigs}')
