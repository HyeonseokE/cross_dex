"""Raw episode recorder for t47 (same content as the public PhysX wuji1 set; input of t47_to_lerobot.py). Same convention as
t43_raw.RawRecorder / t50_skill.RawRecorder: frame t = measured state BEFORE action t, action t = the controller command after step t.
Used by t47_aspire.py when params['record_raw'] is set; written only for successful episodes."""
import json

import numpy as np

TASK = 't47_trigger_drill_on_block'
KEYS = ['physx_control_step', 'physx_robot_joint_position', 'physx_robot_joint_valid', 'physx_robot_joint_velocity', 'physx_robot_root_state',
        'physx_robot_root_valid', 'physx_sim_time', 'physx_task_articulation_dof_position', 'physx_task_articulation_dof_valid',
        'physx_task_articulation_dof_velocity', 'physx_task_articulation_root_state', 'physx_task_articulation_root_valid',
        'physx_task_rigid_body_state', 'physx_task_rigid_body_valid', 'physx_tcp_state', 'physx_tcp_valid']
ART = '/World/Task/ycb05_power_drill/ycb05_power_drill'
BODY = ['/World/Task/table/table', '/World/Task/ycb05_wood_block/ycb05_wood_block']


class RawRecorder:
    def __init__(self, env):
        self.env, self.F, self.C, self.stage, self.extra, self.trig = env, [], [], [], [], []
        self.obs = env._compute_observation()
        self.state_keys = [(k, int(np.asarray(v).size)) for k, v in self.obs['state'].items()]

    def frame(self):
        s = self.env._physx_ground_truth_trace.snapshot()
        o = {k: np.asarray(s[k]).copy() for k in KEYS}
        o['state'] = np.concatenate([np.asarray(self.obs['state'][k], float).reshape(-1) for k, _ in self.state_keys])
        self.F.append(o)

    def command(self, obs, stage):
        """after the step: commands of this step, and the task metrics reached (official stage, contacts, trigger)"""
        self.obs = obs
        s = self.env._physx_ground_truth_trace.snapshot()
        self.C.append([np.asarray(s[k]).copy() for k in ('physx_command_tcp_pose', 'physx_command_hand', 'physx_pose_commanded')])
        self.stage.append(str(stage))
        m = dict(getattr(self.env, '_last_ycb05_metrics', None) or {})
        tr = float(m.get('trigger_fraction', 0.0) or 0.0)
        self.extra.append([int(m.get('stage', -9)), int(bool(m.get('wood_drill_contact', False))), int(bool(m.get('index_trigger_contact', False))), int(tr >= .8)])
        self.trig.append(tr)

    def save(self, ep_dir, meta):
        n = len(self.C)
        c = [np.stack([x[i] for x in self.C]) for i in range(3)]
        np.savez_compressed(ep_dir / 'raw.npz', command_tcp_pose=c[0], command_hand=c[1], pose_commanded=c[2], stage=np.array(self.stage),
                            task_flags=np.array(self.extra, np.int16), trigger_fraction=np.array(self.trig, np.float32),
                            **{k: np.stack([f[k] for f in self.F[:n]]) for k in self.F[0]})
        env = self.env
        jn = {s: list(env._robots[s].joint_names) for s in ('right', 'left')}
        order = {s: [jn[s][i] for i in env._hand_joint_ids[s]] for s in jn}
        (ep_dir / 'raw.json').write_text(json.dumps(dict(
            meta, frames=n, task=TASK, robot_joint_names=jn, hand_control_order=order, rigid_body_names=BODY,
            rigid_body_sources=['physx_tensor_view'] * len(BODY), articulation_names=[ART], articulation_dof_names={ART: ['power_drill_Trigger_joint']},
            state_keys=self.state_keys, task_flag_names=['official_stage', 'wood_drill_contact', 'index_trigger_contact', 'trigger_pressed'],
            control_dt=float(env._control_dt), physics_dt=float(env._physics_dt), n_substeps=int(env._n_substeps),
            environment_class=type(env).__module__), indent=1))
