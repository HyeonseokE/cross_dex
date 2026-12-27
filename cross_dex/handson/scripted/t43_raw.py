"""Raw episode recorder for t43 (same content as the public PhysX wuji1 set; input of t43_to_lerobot.py). Same convention as
t50_skill.RawRecorder: frame t = measured state BEFORE action t, action t = the controller command after step t.
Used by t43_skill.py and t43_aspire.py when params['record_raw'] is set; written only for successful episodes."""
import json

import numpy as np

TASK = 't43_squeeze_scissors'
KEYS = ['physx_control_step', 'physx_robot_joint_position', 'physx_robot_joint_valid', 'physx_robot_joint_velocity', 'physx_robot_root_state',
        'physx_robot_root_valid', 'physx_sim_time', 'physx_task_articulation_dof_position', 'physx_task_articulation_dof_valid',
        'physx_task_articulation_dof_velocity', 'physx_task_articulation_root_state', 'physx_task_articulation_root_valid',
        'physx_task_rigid_body_state', 'physx_task_rigid_body_valid', 'physx_tcp_state', 'physx_tcp_valid']
ART = '/World/Task/d05_scissors_root_body/d05_scissors_root_body'
BODY = ['/World/Task/table/table']


class RawRecorder:
    def __init__(self, env):
        self.env, self.F, self.C, self.stage, self.extra = env, [], [], [], []
        self.obs = env._compute_observation()
        self.state_keys = [(k, int(np.asarray(v).size)) for k, v in self.obs['state'].items()]

    def frame(self):
        s = self.env._physx_ground_truth_trace.snapshot()
        o = {k: np.asarray(s[k]).copy() for k in KEYS}
        o['state'] = np.concatenate([np.asarray(self.obs['state'][k], float).reshape(-1) for k, _ in self.state_keys])
        self.F.append(o)

    def command(self, obs, stage):
        """after the step: commands of this step, and the task metrics reached (cut count, contacts) for the manifest"""
        self.obs = obs
        s = self.env._physx_ground_truth_trace.snapshot()
        self.C.append([np.asarray(s[k]).copy() for k in ('physx_command_tcp_pose', 'physx_command_hand', 'physx_pose_commanded')])
        self.stage.append(str(stage))
        m = dict(getattr(self.env, '_d_last_metrics', None) or {})
        self.extra.append([int(self.env._d05_cut_count), int(bool(m.get('fully_lifted', False))),
                           int(bool(m.get('fixed_handle_contact', False))), int(bool(m.get('moving_handle_contact', False)))])

    def save(self, ep_dir, meta):
        n = len(self.C)
        c = [np.stack([x[i] for x in self.C]) for i in range(3)]
        np.savez_compressed(ep_dir / 'raw.npz', command_tcp_pose=c[0], command_hand=c[1], pose_commanded=c[2], stage=np.array(self.stage),
                            task_flags=np.array(self.extra, np.int16), **{k: np.stack([f[k] for f in self.F[:n]]) for k in self.F[0]})
        env = self.env
        jn = {s: list(env._robots[s].joint_names) for s in ('right', 'left')}
        order = {s: [jn[s][i] for i in env._hand_joint_ids[s]] for s in jn}
        (ep_dir / 'raw.json').write_text(json.dumps(dict(
            meta, frames=n, task=TASK, robot_joint_names=jn, hand_control_order=order, rigid_body_names=BODY,
            rigid_body_sources=['physx_tensor_view'], articulation_names=[ART], articulation_dof_names={ART: ['d05_scissors_hinge']},
            state_keys=self.state_keys, task_flag_names=['cuts', 'lifted', 'fixed_contact', 'moving_contact'],
            control_dt=float(env._control_dt), physics_dt=float(env._physics_dt), n_substeps=int(env._n_substeps),
            environment_class=type(env).__module__), indent=1))
