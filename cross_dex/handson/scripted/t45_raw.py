"""Raw episode recorder for t45 (same content as the public PhysX wuji1 set; input of t45_to_lerobot.py). Same convention as
t50_skill.RawRecorder: frame t = measured state BEFORE action t, action t = the controller command after step t.
Used by t45_aspire.py when params['record_raw'] is set; written only for successful episodes."""
import json

import numpy as np

TASK = 't45_stir_pot'
KEYS = ['physx_control_step', 'physx_robot_joint_position', 'physx_robot_joint_valid', 'physx_robot_joint_velocity', 'physx_robot_root_state',
        'physx_robot_root_valid', 'physx_sim_time', 'physx_task_rigid_body_state', 'physx_task_rigid_body_valid', 'physx_tcp_state', 'physx_tcp_valid']
BODY = [f'/World/Task/B320Benchmark/{x}' for x in ('dutch_oven', 'dutch_oven_lid', 'spoon')]      # order of the public set (checked by the converter)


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

    def command(self, obs, right, left, env):
        """after the step: commands of this step, and the task metrics reached (degrees, sectors, contacts, pot drift in mm) for the manifest"""
        self.obs = obs
        s = env._physx_ground_truth_trace.snapshot()
        self.C.append([np.asarray(s[k]).copy() for k in ('physx_command_tcp_pose', 'physx_command_hand', 'physx_pose_commanded')])
        self.stage.append(f'{right}|{left}')
        m = dict(env._b320_last_metrics or {})
        f = [int(bool(x)) for x in env._b320_condition_flags]
        self.extra.append([int(m.get('stir_accumulated_deg') or 0), int(m.get('stir_checkpoint_count') or 0), *f, int(1e3 * (m.get('pot_drift_m') or 0))])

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
            rigid_body_sources=['physx_tensor_view'] * 3, articulation_names=[], articulation_dof_names={},
            state_keys=self.state_keys, task_flag_names=['stir_deg', 'sectors', 'left_holds', 'right_touched', 'all_sectors', 'over_650_deg', 'pot_still', 'pot_drift_mm'],
            control_dt=float(env._control_dt), physics_dt=float(env._physics_dt), n_substeps=int(env._n_substeps),
            environment_class=type(env).__module__), indent=1))
