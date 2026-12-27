"""Raw episode recorder for t37 (same content and convention as t45_raw.py: frame t = measured state BEFORE action t, action t = the controller command
after step t; input of a later t37_to_lerobot.py). Used by t37_aspire.py when params['record_raw'] is set; written only for successful episodes."""
import json

import numpy as np

from t45_raw import KEYS, RawRecorder as Base

TASK = 't37_scrub_bottle'
FLAGS = ['band', 'progress', 'path_mm', 'scrub_touch', 'left_touch', 'safe_grasp_seen', 'release_seen', 'stability_steps']


class RawRecorder(Base):
    def __init__(self, env):
        super().__init__(env)
        self.bodies = [str(n) for n in env._physx_ground_truth_trace.schema()['physx'].get('rigid_body_names', [])]

    def command(self, obs, right, left, env):
        self.obs = obs; s = env._physx_ground_truth_trace.snapshot(); m = env._hs005_metrics()
        self.C.append([np.asarray(s[k]).copy() for k in ('physx_command_tcp_pose', 'physx_command_hand', 'physx_pose_commanded')])
        self.stage.append(f'{right}|{left}')
        self.extra.append([int(m['hs005_current_band']), int(m['hs005_order_progress']), int(1e3 * float(m['hs005_path_length'])), int(float(m['hs005_scrub_contact_force']) > 1e-6),
                           int(float(m['hs005_left_contact_force']) > 1e-6), int(bool(m['hs005_right_safe_grasp_seen'])), int(bool(m.get('hs005_release_seen', False))), int(m.get('hs005_stability_steps', 0))])

    def save(self, ep_dir, meta):
        n, env = len(self.C), self.env; c = [np.stack([x[i] for x in self.C]) for i in range(3)]
        np.savez_compressed(ep_dir / 'raw.npz', command_tcp_pose=c[0], command_hand=c[1], pose_commanded=c[2], stage=np.array(self.stage), task_flags=np.array(self.extra, np.int16),
                            **{k: np.stack([f[k] for f in self.F[:n]]) for k in self.F[0]})
        jn = {s: list(env._robots[s].joint_names) for s in ('right', 'left')}; order = {s: [jn[s][i] for i in env._hand_joint_ids[s]] for s in jn}
        (ep_dir / 'raw.json').write_text(json.dumps(dict(
            meta, frames=n, task=TASK, robot_joint_names=jn, hand_control_order=order, rigid_body_names=self.bodies, rigid_body_sources=['physx_tensor_view'] * len(self.bodies),
            articulation_names=[], articulation_dof_names={}, state_keys=self.state_keys, task_flag_names=FLAGS, state_arrays=KEYS, control_dt=float(env._control_dt),
            physics_dt=float(env._physics_dt), n_substeps=int(env._n_substeps), environment_class=type(env).__module__), indent=1, default=str))
