"""Static/kinematic check of a t47 grasp target with the real hand MJCF (MuJoCo on CPU, design aid only).

Places the hand (right_palm_link subtree of rokae_<hand>_right.xml) at palm = D @ G with the given hand20 joints,
next to the upright drill (source collision hulls), and reports penetrations per hand body and renders views.
Usage: python mj_check_grasp.py --hand wuji2 --drill-meshes <dir> --author author_keyframes.json
       --retarget retarget_{hand}.json --png out.png [--key q_before_grasp]
"""
import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

XML_DIR = Path(__file__).resolve().parents[4] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'


def build(hand, drill_dir, drill_quat=(1, 0, 0, 0)):
    import mujoco
    src = ET.parse(XML_DIR / f'rokae_{hand}_right.xml').getroot()
    root = ET.Element('mujoco', model='t47check')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true')
    if src.find('default') is not None:
        root.append(copy.deepcopy(src.find('default')))
    asset = ET.SubElement(root, 'asset')
    for m in src.find('asset'):
        if m.tag == 'mesh':
            m = copy.deepcopy(m); m.set('file', str((XML_DIR / m.get('file')).resolve())); asset.append(m)
    names = [f'power_drill_Collider{i}_m' for i in range(1, 14)] + [f'power_drill_Trigger_Collider{i}_m' for i in range(1, 4)]
    for n in names:
        ET.SubElement(asset, 'mesh', name=n, file=str(Path(drill_dir, n + '.obj').resolve()))
    wb = ET.SubElement(root, 'worldbody')
    ET.SubElement(wb, 'light', pos='0 0 1.5', dir='0 0 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(wb, 'geom', type='plane', size='1 1 0.01', pos='0 0 -0.094', rgba='0.5 0.4 0.3 1')
    mount = ET.SubElement(wb, 'body', name='mount', mocap='true')
    palm = next(b for b in src.iter('body') if b.get('name') == 'right_palm_link')
    parent = next(b for b in src.iter('body') if any(c is palm for c in b))
    holder = ET.SubElement(mount, 'body', name='holder')
    if parent.get('childclass'):
        holder.set('childclass', parent.get('childclass'))
    pb = copy.deepcopy(palm); pb.set('pos', '0 0 0'); pb.attrib.pop('quat', None); holder.append(pb)
    drill = ET.SubElement(wb, 'body', name='drill', quat=' '.join(map(str, drill_quat)))
    for n in names:
        ET.SubElement(drill, 'geom', type='mesh', mesh=n, name=n, rgba='1 0.2 0.2 1' if 'Trigger' in n else '0.9 0.5 0.1 0.6',
                      contype='1', conaffinity='1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def main():
    import mujoco
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--drill-meshes', required=True)
    ap.add_argument('--author', required=True); ap.add_argument('--retarget', required=True)
    ap.add_argument('--key', default='q_grasp'); ap.add_argument('--png', default=None)
    ap.add_argument('--offset', default='0,0,0', help='extra palm offset in the drill frame (m)')
    a = ap.parse_args()
    kf = json.loads(Path(a.author).read_text())['aggregate']
    rt = json.loads(Path(a.retarget.format(hand=a.hand)).read_text())
    G = np.asarray(kf['palm_in_drill_grasp']['T']) @ np.asarray(rt['X_palm_offset'])
    G[:3, 3] += np.array([float(v) for v in a.offset.split(',')])
    q = rt['keyframes'][a.key]['q']
    m = build(a.hand, a.drill_meshes)
    d = mujoco.MjData(m)
    d.mocap_pos[0] = G[:3, 3]
    qq = R.from_matrix(G[:3, :3]).as_quat(); d.mocap_quat[0] = [qq[3], qq[0], qq[1], qq[2]]
    for n, v in zip(rt['joint_names'], q):
        d.qpos[m.joint(n).qposadr[0]] = v
    mujoco.mj_forward(m, d)
    pen = {}
    for c in d.contact[:d.ncon]:
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if 'drill' not in (b1, b2):
            continue
        hb = b2 if b1 == 'drill' else b1
        other = m.geom(c.geom1 if b1 == 'drill' else c.geom2).name
        key = f'{hb}<->{other}'
        pen[key] = min(pen.get(key, 0.0), float(c.dist))
    print(json.dumps(dict(hand=a.hand, key=a.key, palm=G[:3, 3].round(4).tolist(),
                          penetrations_mm={k: round(v * 1000, 1) for k, v in sorted(pen.items(), key=lambda x: x[1])}), indent=0))
    if a.png:
        r = mujoco.Renderer(m, 360, 480)
        cam = mujoco.MjvCamera(); cam.lookat[:] = [0.02, -0.03, 0.0]; cam.distance = 0.42; cam.elevation = -20
        imgs = []
        for az in (0, 90, 180, 270):
            cam.azimuth = az; r.update_scene(d, cam); imgs.append(r.render())
        from PIL import Image
        Image.fromarray(np.concatenate([np.concatenate(imgs[:2], 1), np.concatenate(imgs[2:], 1)], 0)).save(a.png)


if __name__ == '__main__':
    main()
