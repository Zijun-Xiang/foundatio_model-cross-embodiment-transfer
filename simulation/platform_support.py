"""Analytic tabletop rectangles for props; never robot/clamp collision geometry."""
import numpy as np


def rectangles_from_cad(design, detail):
    """Return support rectangles, front slots and platform height, all in mm."""
    width, depth, height = [float(design['bench'][k]) for k in ['width', 'depth', 'nominal_height']]
    cut = detail['tile']['cutout']
    if cut.get('open_to_front_edge') is not True:
        raise ValueError('Analytic support requires front-open base slots')
    footprint = cut.get('design_keepout_xy', cut.get('baseplate_footprint_xy'))
    if footprint is None:
        raise ValueError('Missing explicit base slot footprint')
    bx, by = map(float, footprint)
    clearance = float(cut['clearance'])
    if not np.isfinite([width, depth, height, bx, by, clearance]).all() or min(width, depth, height, bx, by) <= 0 or clearance < 0:
        raise ValueError('Invalid platform or keepout dimensions')
    slots = []
    for side in ['left', 'right']:
        x, y = map(float, design['robot_layout'][side+'_base_center_from_front_left'])
        slot = [x-bx/2-clearance, x+bx/2+clearance, 0., y+by/2+clearance]
        if not (0 <= slot[0] < slot[1] <= width and 0 < slot[3] < depth):
            raise ValueError('Base slot outside nominal platform')
        slots.append(slot)
    xs = sorted(set([0., width]+[v for r in slots for v in r[:2]]))
    ys = sorted(set([0., depth]+[r[3] for r in slots]))
    rectangles = []
    for y0, y1 in zip(ys, ys[1:]):
        runs = []
        for x0, x1 in zip(xs, xs[1:]):
            cx, cy = (x0+x1)/2, (y0+y1)/2
            if any(a < cx < b and c < cy < e for a, b, c, e in slots):
                continue
            if runs and runs[-1][1] == x0:
                runs[-1][1] = x1
            else:
                runs.append([x0, x1, y0, y1])
        rectangles.extend(runs)
    return rectangles, slots, height
