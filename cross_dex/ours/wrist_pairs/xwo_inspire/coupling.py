"""Inspire's coupled (mimic) finger joints for the colleague's hand model (RSS2027, 2026-11-25).

Their PadFK treats all 12 Inspire finger joints as independent. The hand has 6 driver joints; the other 6 follow
q_mimic = multiplier * q_driver + offset (URDF mimic tags, = the PhysX mimic joints of the DexVerse asset; inspire_bridge.json).
couple(fk, mimic) wraps poses / pads / denormalize of one PadFK instance so every posture it evaluates or returns obeys the
coupling (the mimic entries of the input are ignored). expand(q6, names6, fk, mimic) turns driver values into the 12-joint vector.
"""
import torch


def _idx(fk, mimic):
    im = [fk.qidx[m] for m in mimic]; ip = [fk.qidx[mimic[m][0]] for m in mimic]
    a = torch.tensor([mimic[m][1] for m in mimic], dtype=torch.float32); b = torch.tensor([mimic[m][2] for m in mimic], dtype=torch.float32)
    return im, ip, a, b


def couple(fk, mimic):
    im, ip, a, b = _idx(fk, mimic); n0, d0, p0, s0 = fk.normalize, fk.denormalize, fk.poses, fk.pads

    def phys(q):
        q = q.clone(); q[..., im] = a.to(q) * q[..., ip] + b.to(q); return q

    def proj(q, normalized):
        return n0(phys(d0(q))) if normalized else phys(q)
    fk.poses = lambda q, normalized=True: p0(proj(q, normalized), normalized)
    fk.pads = lambda q, normalized=True: s0(proj(q, normalized), normalized)
    fk.denormalize = lambda q: phys(d0(q))
    fk.coupled = True
    return fk


def expand(q6, names6, fk, mimic):
    """q6 [N, 6] driver values in the order names6 -> [N, dof] in fk.joint_names order."""
    q6 = torch.as_tensor(q6, dtype=torch.float32); out = torch.zeros(len(q6), len(fk.joint_names))
    for i, n in enumerate(names6):
        out[:, fk.qidx[n]] = q6[:, i]
    im, ip, a, b = _idx(fk, mimic); out[:, im] = a * out[:, ip] + b
    return out
