"""Self-residual module on task data (RSS2027 detail restoration, 2026-11-23; dexlatent venv).

The shared space (E_h, D_h) and the multi-hand DP stay fixed. For each hand h a small MLP f_h(z) learns the self residual
of the task demos: r_h = q* - D_h(E_h(q*)), q* = h's recorded GraspKettle finger actions (teleop pickle, normalized joints).
At evaluation the policy's z is decoded as D_h(z) + f_h(z) (server.json "residual_fix", crosshand_dp/server.py).
Episodes --holdout (default 45-49) are left out of training and reported separately; the policy itself was trained on
all 50, so the module is fitted on the same demos the DP saw.
--train_tasks T1,T2,... fits f_h on those tasks' demos instead (task-holdout test, 2026-11-23: e.g. the other three
tasks, then evaluated on --task); when --task is not among them, all of --task's episodes count as held out.
--other_task_hands h1,h2 (2026-11-25, composition/diagonal models): only these hands use --train_tasks (their demos of
--task are unseen by the policy, so f_h must not see them either); the other hands are fitted on --task as usual.
--holdout_all (2026-11-25, one module per hand for all tasks the policy was trained on): the --holdout episodes of
every training task are left out (not only --task's) and the json also reports the held-out error per task
("holdout_by_task"); with --train_tasks = all tasks this gives a task-independent f_h (pi05_space/make_rfix_all.sh).
Output file has the layout of cross_dex.ours.diag.decoder_fix (so its `build` and diag/pkl_replay.sh `fixed` also work).

  cd /workspace/codes/dexverse/DexLatent && PYTHONPATH=/workspace/codes/cross_dex python -m \
     cross_dex.ours.crosshand_dp.residual_fix --latent_ckpt <space model.pt> --out <fix.pt> [--json <m.json>]
"""
import argparse
import json

import numpy as np
import torch

from cross_dex.ours.diag.decoder_fix import demo_q, encdec, mlp, tip_mm

TASK = "Dexverse-GraspKettle-v0"
HANDS = "shadow,inspire,sharpa,wuji,allegro,leap"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent_ckpt", required=True)
    ap.add_argument("--hands", default=HANDS)
    ap.add_argument("--task", default=TASK, help="evaluation task (and the training task unless --train_tasks)")
    ap.add_argument("--train_tasks", default="", help="comma list; default = --task")
    ap.add_argument("--other_task_hands", default="", help="comma list: only these hands use --train_tasks (others: --task)")
    ap.add_argument("--holdout", default="45-49")
    ap.add_argument("--holdout_all", action="store_true", help="hold out --holdout episodes of every training task")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.replay import episode_list
    tr = load(a.latent_ckpt)
    for m in tr.autoencoders.values():
        m.eval()
    hands = a.hands.split(","); hold = set(episode_list(a.holdout))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    out, nets, used = {}, {}, {}
    oth = set(a.other_task_hands.split(",")) if a.other_task_hands else set()
    assert not oth or a.train_tasks, "--other_task_hands needs --train_tasks"
    for h in hands:
        M = tr.hand_models[h]; n = M.dof_count()
        tt = a.train_tasks.split(",") if a.train_tasks else [a.task]
        if oth and h not in oth:
            tt = [a.task]
        used[h] = ",".join(tt)
        _, dq, _ = demo_q(tr, a.task, h)
        if a.task in tt:
            qtr = [v for k, v in dq.items() if k not in hold]; qte = torch.cat([v for k, v in dq.items() if k in hold])
        else:
            qtr = []; qte = torch.cat(list(dq.values()))
        byt = {}
        if a.holdout_all:
            qtr = []; qte = []
            for t in tt:
                d = dq if t == a.task else demo_q(tr, t, h)[1]
                qtr += [v for k, v in d.items() if k not in hold]; byt[t] = torch.cat([v for k, v in d.items() if k in hold])
            qte = torch.cat(list(byt.values()))
        else:
            for t in tt:
                if t != a.task:
                    qtr += list(demo_q(tr, t, h)[1].values())
        qtr = torch.cat(qtr)
        ztr, str_ = encdec(tr, h, qtr); zte, ste = encdec(tr, h, qte)
        net = mlp(n).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        Z, R = ztr.to(dev), (qtr - str_).to(dev)
        for it in range(a.steps):
            b = torch.randint(0, len(Z), (4096,), device=dev)
            opt.zero_grad(); loss = ((net(Z[b]) - R[b]) ** 2).mean(); loss.backward(); opt.step(); sched.step()
            if it % 5000 == 0:
                print(h, it, f"{loss.item():.2e}", flush=True)
        net = net.cpu().eval(); nets[h] = net
        with torch.no_grad():
            ftr = (str_ + net(ztr)).clamp(-1, 1); fte = (ste + net(zte)).clamp(-1, 1)
        out[h] = {"train_tasks": used[h], "train_frames": len(qtr), "holdout_frames": len(qte),
                  "train_tip_mm_before": float(tip_mm(M, qtr, str_).mean()), "train_tip_mm_after": float(tip_mm(M, qtr, ftr).mean()),
                  "holdout_tip_mm_before": float(tip_mm(M, qte, ste).mean()), "holdout_tip_mm_after": float(tip_mm(M, qte, fte).mean())}
        for t, q in byt.items():
            _z, _s = encdec(tr, h, q)
            with torch.no_grad():
                _f = (_s + net(_z)).clamp(-1, 1)
            out[h].setdefault("holdout_by_task", {})[t] = {"frames": len(q), "tip_mm_before": float(tip_mm(M, q, _s).mean()), "tip_mm_after": float(tip_mm(M, q, _f).mean())}
        print(h, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[h].items()}), flush=True)
    torch.save({"latent_ckpt": a.latent_ckpt, "pairs": None, "task": a.task, "train_tasks": a.train_tasks or a.task, "train_tasks_by_hand": used, "holdout": a.holdout, "holdout_all": a.holdout_all, "hands": hands,
                "steps": a.steps, "kind": "self_residual_task",
                "state_dicts": {h: nets[h].state_dict() for h in hands},
                "dof": {h: tr.hand_models[h].dof_count() for h in hands}}, a.out)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
