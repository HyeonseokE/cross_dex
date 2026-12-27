"""t37 (hs005 scrub bottle) judge with each hand's own fingertip points -- one place for collection and policy evaluation.

The task predicate reads fingertip points from the module constants _B02_WUJI_(LEFT_)FINGERTIP_LOCAL_OFFSETS
(Wuji1 tip-mesh centres, +z of link4). For other hands those points are not on the fingertips. `install` replaces only
those two constants in this process with the hand's own tip points (t37_retarget_<hand>.json: predicate_tip_offsets).
Conditions, thresholds, band order and time limits are untouched. Wuji1: no change.

What the constants feed in hs005 (abc_collection_env, read only):
  - _hs005_brush_grasp_state -> _hs005_safe_brush_grasp_geometry(brush, _wuji_fingertip_positions('right')):
      (a) right safe grasp (right_safe_grasp_now / _seen, needed for every valid scrub sample)
      (b) bristle touch by a fingertip (a valid scrub sample needs no touch)
  - _hs005_hand_clear uses _a06_hand_points (body points), NOT these constants -> release clearance unchanged.
  - left constants: no hs005 use (other tasks / direct_hand_servo_state diagnostics only).

`attach_shadow(env)` keeps the ORIGINAL (Wuji1-constant) values beside them, per physics substep, read only:
  orig safe seen, first substep of it, orig bristle-touch substeps. `orig_success(...)` then gives the original judge
  (approximation: hand-tip success AND orig safe grasp seen before the first band AND no orig bristle touch while
  scrubbing).
"""
import json
from pathlib import Path

import numpy as np

CONSTS = (('right', '_B02_WUJI_FINGERTIP_LOCAL_OFFSETS'), ('left', '_B02_WUJI_LEFT_FINGERTIP_LOCAL_OFFSETS'))
_ORIG = {}


def load_offsets(path_or_dict, hand):
    if isinstance(path_or_dict, dict):
        return path_or_dict
    d = json.loads(Path(str(path_or_dict).format(hand=hand)).read_text())
    return {s: d[s]['predicate_tip_offsets'] for s in ('right', 'left')}


def install(hand, offsets):
    """Swap the predicate tip constants for this hand (process-wide). Returns {side: {tip: offset}} or None (wuji1/none)."""
    import handson.sim.isaaclab.abc_collection_env as abc
    for side, const in CONSTS:
        _ORIG.setdefault(const, getattr(abc, const))
    if hand == 'wuji1' or not offsets:
        return None
    offsets = load_offsets(offsets, hand)
    for side, const in CONSTS:
        setattr(abc, const, {k: (v[0], np.asarray(v[1], dtype=np.float64)) for k, v in offsets[side].items()})
    return {s: {k: v[1] for k, v in offsets[s].items()} for s in offsets}


class Shadow:
    """Original-constant grasp / bristle-touch values per substep, beside the installed (hand-tip) judge."""

    def __init__(self, env):
        import handson.sim.isaaclab.abc_collection_env as abc
        self.abc, self.env = abc, env
        self.reset()
        orig_fn = env._hs005_brush_grasp_state

        def wrapped():
            out = orig_fn()
            try:
                self._sample()
            except Exception:
                pass
            return out
        env._hs005_brush_grasp_state = wrapped

    def reset(self):
        self.safe_seen = False
        self.safe_first = None
        self.touch_substeps = 0
        self.touch_scrub_substeps = 0
        self.n = 0
        self.progress_at_safe = None

    def _sample(self):
        abc, env = self.abc, self.env
        const = CONSTS[0][1]
        if const not in _ORIG or getattr(abc, const) is _ORIG[const]:
            return
        brush = env._current_body_matrix('hs005_brush')
        if brush is None:
            return
        cur = getattr(abc, const)
        setattr(abc, const, _ORIG[const])
        try:
            tips = env._wuji_fingertip_positions('right')
        finally:
            setattr(abc, const, cur)
        safe, touch, _err, _cnt = type(env)._hs005_safe_brush_grasp_geometry(brush, tips)
        eps = abc._HS005_CONTACT_FORCE_EPSILON
        views = env._hs005_contact_views
        right_contact = env._c04_contact_force(views.get('right_brush')) > eps
        scrub = env._c04_contact_force(views.get('brush_bottle')) > eps
        safe = bool(safe and right_contact)       # same as the task: safe_now = geometry and right contact
        self.n += 1
        if safe and not self.safe_seen:
            self.safe_seen, self.safe_first = True, self.n
            self.progress_at_safe = int(getattr(env, '_hs005_order_progress', 0))
        if touch:
            self.touch_substeps += 1
            if scrub:
                self.touch_scrub_substeps += 1

    def summary(self, success_hand):
        return dict(orig_judge_note='orig_success is an APPROXIMATION of the original (Wuji1-constant) judge: hand-tip success '
                                    'AND orig safe grasp (geometry + right contact) seen before the first band AND no orig '
                                    'bristle touch while brush-bottle contact (substep sampling)',
                    orig_safe_seen=self.safe_seen, orig_safe_first_substep=self.safe_first,
                    orig_progress_at_safe=self.progress_at_safe, orig_touch_substeps=self.touch_substeps,
                    orig_touch_scrub_substeps=self.touch_scrub_substeps,
                    orig_success=bool(success_hand and self.safe_seen and (self.progress_at_safe or 0) == 0
                                      and self.touch_scrub_substeps == 0))


def attach_shadow(env):
    return Shadow(env)
