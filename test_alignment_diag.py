"""Diagnose alignment quality on the sample images."""
import sys, logging
logging.basicConfig(level=logging.INFO)
sys.path.insert(0, 'src')

import cv2, numpy as np
from boardinspect.imaging.preprocess import preprocess
from boardinspect.registration.cascade import REGISTRATION_CASCADE
from boardinspect.config import DEFAULT_CONFIG

ref = cv2.imread('data/samples/Reference_001.png')

for fname in ['Missing_001_C3.png', 'Missing_001_U1.png', 'Missing_001_R2_D1.png']:
    insp = cv2.imread(f'data/samples/{fname}')

    ref_reg  = preprocess(ref,  DEFAULT_CONFIG, stage='registration')
    insp_reg = preprocess(insp, DEFAULT_CONFIG, stage='registration')

    print(f'\n{fname}: ref_reg={ref_reg.shape} insp_reg={insp_reg.shape}')

    result = REGISTRATION_CASCADE.register(ref_reg, insp_reg, DEFAULT_CONFIG)
    print(f'  method={result.method}  status={result.status}  quality={result.quality:.4f}')
    print(f'  transform=\n{result.transform}')

    # Check how well U1 region aligns after warp
    from boardinspect.coordinates import normalized_to_pixel
    comp_ref  = preprocess(ref,  DEFAULT_CONFIG, stage='comparison')
    comp_insp = preprocess(insp, DEFAULT_CONFIG, stage='comparison')
    comp_h, comp_w = comp_ref.shape[:2]
    reg_h, reg_w = ref_reg.shape[:2]
    sx = comp_w / reg_w; sy = comp_h / reg_h

    T = result.transform.copy().astype(np.float64)
    T[0,2] *= sx; T[1,2] *= sy
    warped = cv2.warpAffine(comp_insp, T.astype(np.float32), (comp_w, comp_h))

    for name, box in [('R2',(0.455,0.085,0.090,0.130)),('U1',(0.370,0.210,0.205,0.430))]:
        bx,by,bw,bh = normalized_to_pixel(box, comp_w, comp_h, min_size=8)
        ref_crop = comp_ref[by:by+bh, bx:bx+bw]
        warp_crop = warped[by:by+bh, bx:bx+bw]
        from boardinspect.comparison.template import TEMPLATE_MATCH_SIGNAL
        # Direct crop comparison (no search window)
        from boardinspect.comparison.interface import SignalResult
        import cv2 as _cv2
        rm = _cv2.matchTemplate(warp_crop, ref_crop, _cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = _cv2.minMaxLoc(rm)
        print(f'  {name} direct warp score: {max_val:.3f}')
