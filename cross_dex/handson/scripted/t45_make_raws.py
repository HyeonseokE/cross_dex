"""t45: list of the chosen recordings of one hand for t45_to_lerobot.py. Usage: t45_make_raws.py <confirmed.json> <select.json> <hand> <collect root of this
server> <out.json>. Recordings of another server are expected under <collect root>/../from_<server>/<collection>/<try>."""
import json
import sys
from pathlib import Path


def main():
    C, S, hand, root, out = json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
    here, X = root.parts[3], []
    for e in S['layouts']:
        c = C[hand][str(e)]
        p = Path(c['dir'])
        d = p if c['server'] == here else root.parent / f"from_{c['server']}" / p.parts[-3] / p.name
        assert (d / 'raw.npz').exists(), d
        g = c['stages'] or {}
        X.append(dict(raw=str(d), ref_ep=e, attempts=c['attempt'] + 1,
                      generated_by='t45 scripted closed-loop skill; pick, way, regrasp and stirring values read from author demos and tuned for this layout',
                      skill_parameters=dict(code=c['code'], recording=f"{p.parts[-3]}/{p.name}", server=c['server'], pick=g.get('pick'), drop={k: v for k, v in (g.get('drop') or {}).items() if k != 'tuned'},
                                            regrasp=(g.get('regrasp') or {}).get('demo'), stir=g.get('stir'), executed_max_overlap_mm=c['overlap'])))
    out.write_text(json.dumps(X))
    v = [c['skill_parameters']['executed_max_overlap_mm'] for c in X]
    print(hand, len(X), 'largest executed overlap mm', max(x for x in v if x is not None), 'unknown', sum(x is None for x in v))


if __name__ == '__main__':
    main()
