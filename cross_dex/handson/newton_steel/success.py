"""State + contact-force reimplementation of the native HandsOn success checks for t37/t43/t45/t47/t50.

Source of every rule: the public HandsOn Isaac Lab envs (see the per-task notes). Native checks read PhysX
contact-force matrices; here the same body pairs are read from Newton SolverSteel's per-contact force
observable (|f| summed over contact points). Substep-count constants of the native 120/240 Hz loops are
converted to the recorded 150 Hz physics rate by time. Deviations are listed in NOTES.
"""
import math

import numpy as np

PHYSICS_HZ = 150.0


def _steps(seconds):
    return max(1, int(math.ceil(seconds * PHYSICS_HZ - 1e-9)))


def rot(q):  # xyzw -> 3x3
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def hand(side):
    return lambda n: n == f'{side}_palm_link' or n.startswith(f'{side}_finger')


class Base:
    """groups: name -> predicate(body leaf name). pairs: list of (groupA, groupB) whose force is needed."""
    groups = {}
    pairs = []
    hold_steps = 1          # consecutive control steps with success_now
    notes = ''

    def __init__(self, ctx):
        self.ctx = ctx
        self.count = 0
        self.success_step = None
        self.failure = None
        self.failure_step = None
        self.trace = []

    def substep(self, s):
        pass

    def success_now(self, s):
        return False

    def control(self, step, s):
        if self.success_step is not None or self.failure is not None:
            return
        ok = bool(self.success_now(s))
        self.count = self.count + 1 if ok else 0
        if self.count >= self.hold_steps:
            self.success_step = step
        self.trace.append(self.metrics(s))

    def fail(self, reason, step=None):
        if self.failure is None and self.success_step is None:
            self.failure = reason
            self.failure_step = step

    def metrics(self, s):
        return {}


# --------------------------------------------------------------------------------------------- t43
class T43(Base):
    """d_collection_env.py _update_d05_cut_state/_d05_metrics: lifted >= 35 mm above table top (table z+0.89),
    both scissors bodies touched by a hand (>= 0.15 N), 3 open(>=0.52)/close(<=0.20) cycles held 3 substeps
    each at 120 Hz while active; inactive 15 substeps resets the phase (not the count)."""
    groups = {'hands': lambda n: hand('left')(n) or hand('right')(n),
              'fixed': lambda n: n == 'd05_scissors_fixed', 'moving': lambda n: n == 'd05_scissors_moving'}
    pairs = [('hands', 'fixed'), ('hands', 'moving')]
    STREAK = _steps(3 / 120)
    INACTIVE = _steps(15 / 120)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.phase, self.cuts, self.streak, self.inactive = 0, 0, 0, 0

    def _m(self, s):
        root = s['pose']['d05_scissors_root_body']
        table = s['pose']['table']
        lifted = root[2] - (table[2] + 0.89) >= 0.035
        fc = s['force'][('hands', 'fixed')] >= 0.15
        mc = s['force'][('hands', 'moving')] >= 0.15
        return lifted, fc, mc, s['dof']['d05_scissors_hinge']

    def substep(self, s):
        if self.phase == 3:
            return
        lifted, fc, mc, angle = self._m(s)
        if not (lifted and fc and mc):
            self.inactive += 1
            self.streak = 0
            if self.inactive >= self.INACTIVE:
                self.phase = 0
            return
        self.inactive = 0
        target = angle >= 0.52 if self.phase in (0, 1) else angle <= 0.20
        self.streak = self.streak + 1 if target else 0
        if self.streak >= self.STREAK:
            self.streak = 0
            if self.phase in (0, 1):
                self.phase = 2
            else:
                self.cuts += 1
                self.phase = 3 if self.cuts >= 3 else 1

    def success_now(self, s):
        lifted, fc, mc, _ = self._m(s)
        return self.cuts >= 3 and lifted and fc and mc

    def metrics(self, s):
        lifted, fc, mc, a = self._m(s)
        return dict(cuts=self.cuts, phase=self.phase, lifted=bool(lifted), fixed=bool(fc), moving=bool(mc), hinge=round(float(a), 3))


# --------------------------------------------------------------------------------------------- t47
class T47(Base):
    """ycb05_semantics.update_ycb05_state (revision 2): settle 0.25 s, wood<->drill/trigger contact for
    0.05 s with the trigger released (<= 20 % of 4 mm) arms PRESS; any right-hand trigger contact with
    >= 80 % pull held 0.5 s = success. Contacts >= 1e-3 N, trigger contacts 2 substeps grace (120 Hz).
    Fails if the drill leaves the workspace."""
    groups = {'idx': lambda n: n.startswith('right_finger2'),
              'wrong': lambda n: n == 'right_palm_link' or (n.startswith('right_finger') and not n.startswith('right_finger2')),
              'trigger': lambda n: n == 'power_drill_Trigger', 'drill': lambda n: n == 'ycb05_power_drill',
              'wood': lambda n: n == 'ycb05_wood_block'}
    pairs = [('idx', 'trigger'), ('wrong', 'trigger'), ('wood', 'drill'), ('wood', 'trigger')]
    GRACE = _steps(2 / 120)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.stage, self.settle, self.tc, self.press = 0, 0.0, 0.0, 0.0
        self.g_idx = self.g_wrong = 0
        self.q0 = ctx['dof0']['power_drill_Trigger_joint']
        self.done = False

    def substep(self, s):
        if self.stage in (4, 5):
            return
        dt = 1 / PHYSICS_HZ
        f = s['force']
        idx = f[('idx', 'trigger')] >= 1e-3
        wrong = f[('wrong', 'trigger')] >= 1e-3
        self.g_idx = self.GRACE if idx else max(0, self.g_idx - 1)
        self.g_wrong = self.GRACE if wrong else max(0, self.g_wrong - 1)
        idx, wrong = idx or self.g_idx > 0, wrong or self.g_wrong > 0
        wood = f[('wood', 'drill')] + f[('wood', 'trigger')] >= 1e-3
        p = s['pose']['ycb05_power_drill']
        if not (-0.55 <= p[0] <= 0.18 and -0.65 <= p[1] <= 0.65 and 0.82 <= p[2] <= 1.65):
            self.stage = 4
            self.fail('drill_out_of_workspace', s['step'])
            return
        frac = float(np.clip((s['dof']['power_drill_Trigger_joint'] - self.q0) / 0.004, 0, 1.5))
        self.frac = frac
        if self.stage == 0:
            self.settle += dt
            if self.settle >= 0.25:
                self.stage = 1
            return
        self.tc = self.tc + dt if wood else 0.0
        if not wood:
            self.stage, self.press = 1, 0.0
            return
        if self.stage != 3:
            if self.tc >= 0.05 and frac <= 0.20:
                self.stage = 3
            return
        valid = (idx or wrong) and frac >= 0.80
        self.press = self.press + dt if valid else 0.0
        if self.press >= 0.50:
            self.stage = 5

    def success_now(self, s):
        return self.stage == 5

    def metrics(self, s):
        return dict(stage=self.stage, press=round(self.press, 3), frac=round(getattr(self, 'frac', 0.0), 3))


# --------------------------------------------------------------------------------------------- t50
class T50(Base):
    """core_pitcher_env _update_c04_trigger_state / _c04_spray_aim_metrics: armed after 18 substeps (120 Hz)
    of right-hand grip (>= 0.30 N on spray body links) with trigger <= 0.25 rad; pull >= 0.30 rad with
    right-hand trigger contact latches a cycle; emitting while latched and pulled; at least 1 of 9 cone rays
    hits soil (r 0.135 at plant z+0.02) or plant (perp 0.12). Success = emitting and aimed for 12 control
    steps; emitting while not aimed is a terminal failure."""
    groups = {'rh': hand('right'), 'trig': lambda n: n == 'link_0', 'grip': lambda n: n in ('link_1', 'link_2')}
    pairs = [('rh', 'trig'), ('rh', 'grip')]
    hold_steps = 12
    G_GRASP, G_TRIG, ARM = _steps(5 / 120), _steps(2 / 120), _steps(18 / 120)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.grasp_seen = False
        self.g_grasp = self.g_trig = self.ready = 0
        self.armed = self.latched = self.pulled = self.emitting = False

    def substep(self, s):
        f = s['force']
        grip = f[('rh', 'grip')]
        gripping, touching = grip >= 0.30, grip > 1e-6
        if gripping:
            self.grasp_seen = True
        self.g_grasp = self.G_GRASP if touching else max(0, self.g_grasp - 1)
        if self.g_grasp == 0 and not touching:
            self.grasp_seen = False
        grasp_ok = gripping or (self.grasp_seen and (touching or self.g_grasp > 0))
        tc = f[('rh', 'trig')] > 1e-6
        self.g_trig = self.G_TRIG if tc else max(0, self.g_trig - 1)
        q = s['dof']['joint_0']
        if q <= 0.25:
            self.ready = min(self.ARM, self.ready + 1) if grasp_ok else 0
            self.armed = self.ready >= self.ARM
            self.latched = self.pulled = self.emitting = False
            return
        if not self.armed:
            self.emitting = False
            return
        if q >= 0.30 and (tc or self.g_trig > 0) and grasp_ok and (touching or self.g_grasp > 0):
            self.latched = True
        if self.latched:
            self.pulled = True
        self.emitting = self.latched and self.pulled

    def aimed(self, s):
        p, q = s['pose_full']['link_2']
        R = rot(q)
        nozzle = p + R @ np.array([0, 0.076, 0.072])
        fwd = R[:, 2]
        up = np.array([1.0, 0, 0]) if abs(fwd[2]) > 0.9 else np.array([0, 0, 1.0])
        right = np.cross(fwd, up); right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        plant = s['pose']['plant']
        hits = 0
        for ox, oy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (.7071, .7071), (.7071, -.7071), (-.7071, .7071), (-.7071, -.7071)]:
            d = fwd + 0.25 * (ox * right + oy * upv)
            d /= np.linalg.norm(d)
            hit = False
            zp = plant[2] + 0.02
            if d[2] < -1e-6:
                t = (zp - nozzle[2]) / d[2]
                if t > 0 and np.linalg.norm(nozzle[:2] + t * d[:2] - plant[:2]) <= 0.135:
                    hit = True
            v = plant - nozzle
            proj = float(v @ d)
            if proj > 0 and np.linalg.norm(v - proj * d) <= 0.120:
                hit = True
            hits += hit
        return hits / 9 >= 1 / 9 - 1e-9

    def success_now(self, s):
        aimed = self.aimed(s)
        if self.emitting and not aimed:
            self.fail('trigger_outside_target', s['step'])
        return self.pulled and self.latched and self.emitting and aimed

    def metrics(self, s):
        return dict(armed=self.armed, latched=self.latched, emitting=self.emitting, trigger=round(float(s['dof']['joint_0']), 3))


# --------------------------------------------------------------------------------------------- t45
class T45(Base):
    """b320_bimanual_env _stir_metrics (control rate): left hand on oven (>= 0.10 N, lost < 0.05 N after seen
    = no success), right hand touched spoon once; spoon head (spoon + R[0,0,-0.10]) within 0.025..0.12 m
    radially and 0.16 m vertically of the oven root; accumulate wrapped angle steps <= 35 deg; all 6
    sectors visited and |accumulated| > 650 deg; oven within 0.025 m of its anchor; 12 consecutive steps."""
    groups = {'lh': hand('left'), 'rh': hand('right'), 'oven': lambda n: n == 'dutch_oven', 'spoon': lambda n: n == 'spoon'}
    pairs = [('lh', 'oven'), ('rh', 'spoon')]
    hold_steps = 12

    def __init__(self, ctx):
        super().__init__(ctx)
        self.seen = {'l': False, 'r': False}
        self.lost = False
        self.anchor = None
        self.prev = None
        self.acc = 0.0
        self.sectors = set()

    def success_now(self, s):
        f = s['force']
        fl, fr = f[('lh', 'oven')], f[('rh', 'spoon')]
        if self.seen['l'] and fl < 0.05:
            self.lost = True
        self.seen['l'] |= fl >= 0.10
        self.seen['r'] |= fr >= 0.10
        sp, sq = s['pose_full']['spoon']
        head = sp + rot(sq) @ np.array([0, 0, -0.10])
        oven = s['pose']['dutch_oven']
        rel = head - oven
        r = float(np.linalg.norm(rel[:2]))
        ang = math.atan2(rel[1], rel[0])
        valid = 0.025 <= r <= 0.12 and abs(rel[2]) <= 0.16
        if self.anchor is None and valid and fl >= 0.10 and fr >= 0.10:
            self.anchor = oven.copy()
        if valid and self.seen['l'] and self.seen['r']:
            if self.prev is not None:
                d = (ang - self.prev + math.pi) % (2 * math.pi) - math.pi
                if abs(d) <= math.radians(35):
                    self.acc += d
            self.prev = ang
            self.sectors.add(int((ang + math.pi) / (2 * math.pi) * 6) % 6)
        self._m = dict(fl=round(fl, 3), fr=round(fr, 3), r=round(r, 3), acc_deg=round(math.degrees(self.acc), 1),
                       sectors=len(self.sectors), lost=self.lost)
        return (self.seen['l'] and not self.lost and fl >= 0.10 and self.seen['r'] and len(self.sectors) >= 6
                and abs(math.degrees(self.acc)) > 650 and self.anchor is not None
                and np.linalg.norm(oven - self.anchor) < 0.025)

    def metrics(self, s):
        return getattr(self, '_m', {})


# --------------------------------------------------------------------------------------------- t37
class T37(Base):
    """abc_collection_env _update_hs005_physical_events/_hs005_metrics (240 Hz substeps): left hand holds the
    bottle, right hand the brush, brush touches the bottle with the bristle point (brush local -0.088 x)
    in band lower->middle->upper (bottle-local z 0.06/0.125/0.19 +-0.035, radial err <= 0.035), path >
    0.08 m, bottle displaced <= 0.04 m and upright (15 deg) while scrubbing; then all contacts released,
    hands >= 0.06 m from bottle/brush, both bodies still (0.03 m/s, 0.4 rad/s) for 0.5 s, bottle within
    0.025 m of its start and upright. Out-of-order band = terminal failure.
    Approximation: the geometric 'safe brush grasp' (thumb/finger pinch on the handle box, no fingertip
    near the bristles) is replaced by 'right hand touched the brush'."""
    groups = {'lh': hand('left'), 'rh': hand('right'), 'bottle': lambda n: n == 'Bottle', 'brush': lambda n: n == 'Brush'}
    pairs = [('lh', 'bottle'), ('rh', 'brush'), ('brush', 'bottle')]
    STABLE = _steps(0.5)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.lseen = self.rseen = self.release_seen = False
        self.progress, self.mask, self.path, self.prev = 0, [0, 0, 0], 0.0, None
        self.stable = 0
        self.bottle0 = None
        self.cos15 = math.cos(math.radians(15))
        self.violation = False

    def _band(self, s):
        bp, bq = s['pose_full']['Bottle']
        rp, rq = s['pose_full']['Brush']
        bristle = rp + rot(rq) @ np.array([-0.088, 0, 0])
        bl = rot(bq).T @ (bristle - bp)
        rad_err = abs(np.linalg.norm(bl[:2]) - 0.0347)
        centers = np.array([0.060, 0.125, 0.190])
        band = int(np.argmin(np.abs(centers - bl[2])))
        if abs(centers[band] - bl[2]) > 0.035 or rad_err > 0.035:
            band = -1
        return band, bristle

    def _clear(self, s):
        lp = s['links']['left']
        rp = s['links']['right']
        return (min(np.linalg.norm(p - s['pose']['Bottle']) for p in lp) >= 0.06 and
                min(np.linalg.norm(p - s['pose']['Brush']) for p in rp) >= 0.06)

    def substep(self, s):
        f = s['force']
        lc, rc, bc = f[('lh', 'bottle')] > 1e-6, f[('rh', 'brush')] > 1e-6, f[('brush', 'bottle')] > 1e-6
        self.lseen |= lc
        self.rseen |= rc
        bp, bq = s['pose_full']['Bottle']
        if self.bottle0 is None:
            self.bottle0 = bp.copy()
        disp = float(np.linalg.norm(bp - self.bottle0))
        up = float(rot(bq)[2, 2])
        controlled = disp <= 0.040 and up >= self.cos15
        band, bristle = self._band(s)
        valid = lc and rc and bc and self.rseen and controlled and band >= 0
        if valid:
            if self.progress >= 3:
                if band in (0, 1):
                    self.violation = True
            else:
                exp = self.progress
                if band == exp or (exp > 0 and band == exp - 1):
                    if self.prev is not None:
                        self.path += min(float(np.linalg.norm(bristle - self.prev)), 0.020)
                    if band == exp:
                        self.mask[band] = 1
                        self.progress += 1
                else:
                    self.violation = True
            self.prev = bristle
        else:
            self.prev = None
        if self.violation:
            self.fail('order_violation', s['step'])
        complete = self.progress == 3 and all(self.mask) and self.path > 0.080 and not self.violation
        released = complete and not (lc or rc or bc) and self._clear(s)
        self.release_seen |= released
        v = s['vel']
        still = all(np.linalg.norm(v[n][:3]) <= 0.03 and np.linalg.norm(v[n][3:]) <= 0.40 for n in ('Bottle', 'Brush'))
        stable_now = self.release_seen and released and still and disp <= 0.025 and up >= self.cos15
        self.stable = self.stable + 1 if stable_now else 0
        self._m = dict(progress=self.progress, path=round(self.path, 3), lseen=self.lseen, rseen=self.rseen,
                       release=self.release_seen, stable=self.stable, disp=round(disp, 3))

    def success_now(self, s):
        return self.release_seen and self.stable >= self.STABLE

    def metrics(self, s):
        return getattr(self, '_m', {})


TASKS = {'b320_hs005_sink_bottle_stabilized_scrub': T37, 'd05_scissors_three_cuts': T43,
         'b320_dutch_oven_stabilized_stirring': T45, 'ycb05_drill_point_and_trigger': T47, 'c04_water_plant': T50}
