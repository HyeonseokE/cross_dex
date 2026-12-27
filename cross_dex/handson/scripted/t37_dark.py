"""dark frames of t37 demos beside the author's (share of pixels darker than 16, every 4th pixel, as t45_dark.py / hs_dark.py; a frame is dark above 50 %).
The left wrist camera looks at the dark underside of the counter in the common start pose (author too, ~2/3 of the picture): frames before the left hand has moved 3 cm (at most 90) are counted apart.
  author  t37_dark.py author <author.json> <physx_wuji1_states> [first last]     the public videos of the author, one by one: loaded, measured, deleted
  ours    t37_dark.py ours <ours.json> <render pool> <pool sets root>            videos drawn so far; known files are not measured again
  report  t37_dark.py report <author.json> <ours.json> [out.json] [final.json]                author range per camera (demos with dark frames, share of the demo, longest run) and the demos of ours beyond it"""
import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VIEWS = ('front', 'wrist_left', 'wrist_right')
URL = 'https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/resolve/1ec51a4fc586b1a14caf94a58d95c7475b73dff7/videos/chunk-{:03d}/observation.images.{}/episode_{:06d}.mp4'


def fractions(p):
    import av
    with av.open(str(p)) as v:
        v.streams.video[0].thread_type = 'NONE'
        return [round(float((x.to_ndarray(format='gray')[::4, ::4] < 16).mean()), 3) for x in v.decode(video=0)]


def leaves(tcp):
    """first frame at which the left palm is 3 cm from its start"""
    m = np.where(np.linalg.norm(tcp[:, 1, :3] - tcp[0, 1, :3], axis=1) > .03)[0]
    return int(min(m[0], 90)) if len(m) else 90


def author(e, states):
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts/physx_wuji1')]
    from states import read_episode
    _, s = read_episode(Path(states), f'e{e:06d}'); r = dict(start=leaves(s['physx_tcp_state']))
    for v in VIEWS:
        t = Path(f'/workspace/.tmp/t37v/_dark_{e}_{v}.mp4')
        try:
            urllib.request.urlretrieve(URL.format(e // 1000, v, e), t); r[v] = fractions(t)
        finally:
            t.unlink(missing_ok=True)
    return e, r


def ours(key, d, tcp):
    r = dict(start=leaves(np.load(tcp)['physx_tcp_state']))
    for v in VIEWS:
        r[v] = fractions(Path(d) / v / f'episode_{key[1]:06d}.mp4')
    return key, r


def stats(r, v):
    d = np.array(r[v][r['start']:]) > .5; run = best = 0
    for x in d:
        run = run + 1 if x else 0; best = max(best, run)
    return dict(share=round(float(d.mean()), 4), frames=int(d.sum()), longest=best, first=int(r['start'] + d.argmax()) if d.any() else None, start_dark=int((np.array(r[v][:r['start']]) > .5).sum()))


def main():
    m = sys.argv[1]; f = Path(sys.argv[2]); D = json.loads(f.read_text()) if f.exists() else {}
    if m == 'author':
        a, b = (int(x) for x in (sys.argv[4:6] or (5900, 5999)))
        with ProcessPoolExecutor(3) as q:
            for k, (e, r) in enumerate(q.map(author, [e for e in range(a, b + 1) if str(e) not in D], [sys.argv[3]] * 1000)):
                D[str(e)] = r; f.write_text(json.dumps(D))
        print('author demos', len(D)); return
    if m == 'ours':
        P, S, J = Path(sys.argv[3]), Path(sys.argv[4]), []
        for h in ('sharpa', 'wuji2'):
            for p in sorted((P / h / 'wrist_right').glob('episode_??????.mp4')):
                i = int(p.stem[-6:])
                if f'{h} {i}' not in D and all((P / h / v / p.name).exists() for v in VIEWS):
                    J.append(((h, i), P / h, S / f'physx_{h}_t37_pool/physx_{h}_states/e{i:06d}.npz'))
        with ProcessPoolExecutor(6) as q:
            for (h, i), r in q.map(ours, *zip(*J)) if J else ():
                D[f'{h} {i}'] = r
        f.write_text(json.dumps(D)); print('our demos', len(D), 'new', len(J)); return
    # report: judged by the share of dark frames per camera (author's largest); the longest run is noted only, in frames and as a share of the demo (our demos are about twice as long; coordinator 12-27)
    O = json.loads(Path(sys.argv[3]).read_text()) if Path(sys.argv[3]).exists() else {}
    keep = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else None      # final.json: only the chosen demos, named by their place in the set
    name = {f'{h} {i}': n for h in ('sharpa', 'wuji2') for n, i in enumerate(keep[h])} if keep else {k: k for k in O}
    O = {k: r for k, r in O.items() if k in name}
    q = lambda x, u=100: {p: round(u * float(np.percentile(x, a)), 1) for p, a in (('median', 50), ('p90', 90), ('max', 100))} if len(x) else None  # noqa: E731
    w = lambda x, r, v: x['longest'] / max(len(r[v]), 1)  # noqa: E731
    out = dict(measure='share of pixels darker than 16 above 50 % = dark frame; frames before the left hand has moved 3 cm (at most 90) not counted', rule='share of dark frames per camera not above the largest of the author', author_demos=len(D), author={}, ours={}, beyond={}, mostly_dark_left_wrist={})
    T = lambda R, v: (lambda X: dict(demos=len(X), demos_with_dark_frames=sum(x['frames'] > 0 for x, _ in X), share_percent=q([x['share'] for x, _ in X]), longest_run_frames=q([x['longest'] for x, _ in X], 1), longest_run_share_of_demo_percent=q([w(x, r, v) for x, r in X])))([(stats(r, v), r) for r in R])  # noqa: E731
    for v in VIEWS:
        out['author'][v] = T(D.values(), v); lim = max(stats(r, v)['share'] for r in D.values())
        for h in ('sharpa', 'wuji2'):
            B = {k: r for k, r in O.items() if k.startswith(h)}
            if B:
                out['ours'].setdefault(h, {})[v] = T(B.values(), v)
            for k, r in B.items():
                x = stats(r, v)
                if x['share'] > lim + 1e-9:
                    out['beyond'].setdefault(h, []).append(dict(episode=name[k], camera=v, share_percent=round(100 * x['share'], 1)))
                if v == 'wrist_left' and x['share'] > .5:
                    out['mostly_dark_left_wrist'].setdefault(h, []).append(dict(episode=name[k], share_percent=round(100 * x['share'], 1)))
    out['mostly_dark_left_wrist']['author_demos'] = sum(stats(r, 'wrist_left')['share'] > .5 for r in D.values())
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
