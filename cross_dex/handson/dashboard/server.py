"""Progress dashboard for the scripted Wuji2/Sharpa collection (stdlib only, read-only).

Layout it reads (one folder per run):
  <root>/<task>/iterNN_<YYYYMMDD-HHMM>_<hand>/results.jsonl   skill search iteration (1 line per episode)
  <root>/<task>/collect_<YYYYMMDD-HHMM>_<hand>/results.jsonl  final collection (successes = kept demos)
  each episode line: {"seed", "success", "failure", "last_phase", ...}; PNGs anywhere under the run folder.

Usage: python server.py [--root [NAME=]DIR ...] [--gpu NAME=SHELL_CMD ...] [--port 8765]
  several roots (e.g. one per server, read from the central experiments copy) are merged.
  default root: $WORKSPACE/experiments/<server>/RSS2027/handson/scripted_collect
Open via an SSH tunnel to the container address and port.
"""
import argparse
import collections
import glob
import html
import json
import os
import re
import subprocess
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TASKS = ['t47', 't50', 't43', 't45', 't37']
TASK_NAMES = {'t37': 't37_scrub_bottle', 't43': 't43_squeeze_scissors', 't45': 't45_stir_pot',
              't47': 't47_trigger_drill_on_block', 't50': 't50_water_plant'}
HANDS = ['wuji2', 'sharpa', 'wuji2_rt', 'sharpa_rt']  # *_rt = retargeting-reference track
TARGET = 100
RUN_RE = re.compile(r'^(iter(\d+)|collect)_?(\d{8}-\d{4})?_(\w+)$')
COLORS = {'wuji2': '#2a6fdb', 'sharpa': '#d9622b', 'wuji2_rt': '#7fb0f0', 'sharpa_rt': '#f0a77f'}


def default_root():
    ws = os.environ.get('WORKSPACE', '/workspace')
    exp = os.path.join(ws, 'experiments')
    servers = [d for d in sorted(os.listdir(exp)) if not d.startswith(('_', '.')) and os.path.isdir(os.path.join(exp, d))]
    return os.path.join(exp, servers[0], 'RSS2027', 'handson', 'scripted_collect')


def read_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


ROOTS = {}  # name -> dir
GPU_CMDS = {}  # name -> shell command printing nvidia-smi csv (index,name,util,used,total)
_gpu_cache = {}


def to_url(path):
    for name, d in ROOTS.items():
        if os.path.realpath(path).startswith(os.path.realpath(d) + os.sep):
            return '/file?r=%s&p=%s' % (urllib.parse.quote(name), urllib.parse.quote(os.path.relpath(path, d)))
    return ''


def scan(roots):
    """runs[(task, hand)] = list of dicts sorted by kind/iteration/time (all roots merged)."""
    runs = collections.defaultdict(list)
    for rname, root in roots.items():
        _scan_one(rname, root, runs)
    for key in runs:
        runs[key].sort(key=lambda r: (r['kind'] != 'iter', r['iteration'] or 0, r['stamp']))
    return runs


def _scan_one(rname, root, runs):
    for task_dir in sorted(glob.glob(os.path.join(root, 't*'))):
        task = os.path.basename(task_dir)
        if not os.path.isdir(task_dir):
            continue
        for run_dir in sorted(glob.glob(os.path.join(task_dir, '*'))):
            name = os.path.basename(run_dir)
            m = RUN_RE.match(name)
            if not m or not os.path.isdir(run_dir):
                continue
            hand = m.group(4)
            rows = read_jsonl(os.path.join(run_dir, 'results.jsonl'))
            kind = 'collect' if m.group(1) == 'collect' else 'iter'
            runs[(task, hand)].append(dict(
                name=(f'{rname}:' if len(ROOTS) > 1 else '') + name, dir=run_dir, kind=kind, iteration=int(m.group(2)) if m.group(2) else None,
                stamp=m.group(3) or '', rows=rows, n=len(rows), ok=sum(bool(r.get('success')) for r in rows),
                mtime=max([os.path.getmtime(run_dir)] + [os.path.getmtime(p) for p in glob.glob(os.path.join(run_dir, 'results.jsonl'))])))


def gpu_info():
    cmds = GPU_CMDS or {'local': 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits'}
    rows = []
    for name, cmd in cmds.items():
        hit = _gpu_cache.get(name)
        if hit and time.time() - hit[0] < 60:
            rows += hit[1]
            continue
        try:
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=25).stdout
            r = [[f'{name} ' + line.split(',')[0].strip()] + [c.strip() for c in line.split(',')[1:]]
                 for line in out.strip().splitlines()]
        except Exception as exc:  # noqa: BLE001
            r = [[name, f'failed: {exc}', '', '', '']]
        _gpu_cache[name] = (time.time(), r)
        rows += r
    return rows


def procs():
    try:
        out = subprocess.run(['ps', '-eo', 'pid,etime,args'], capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return []
    keep = []
    for line in out.splitlines()[1:]:
        if 'cross_dex/handson/scripted' in line and 'grep' not in line:
            keep.append(line.strip()[:220])
    return keep


def svg_curve(series, width=520, height=170):
    """series: {hand: [(iteration, ok, n)]} -> success-rate line chart."""
    pad_l, pad_b, pad_t, pad_r = 36, 24, 10, 10
    max_it = max([p[0] for s in series.values() for p in s] + [1])
    def x(i):
        return pad_l + (width - pad_l - pad_r) * (i - 1) / max(max_it - 1, 1)
    def y(v):
        return pad_t + (height - pad_t - pad_b) * (1 - v)
    parts = [f'<svg width="{width}" height="{height}" class="chart">']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                     f'<text x="{pad_l - 4}" y="{y(v) + 4:.1f}" class="ax" text-anchor="end">{int(v * 100)}%</text>')
    for i in range(1, max_it + 1):
        parts.append(f'<text x="{x(i):.1f}" y="{height - 6}" class="ax" text-anchor="middle">{i}</text>')
    for hand, pts in series.items():
        if not pts:
            continue
        c = COLORS.get(hand, '#555')
        coords = [(x(i), y(ok / n if n else 0)) for i, ok, n in pts]
        if len(coords) > 1:
            parts.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (
                c, ' '.join(f'{a:.1f},{b:.1f}' for a, b in coords)))
        for (a, b), (i, ok, n) in zip(coords, pts):
            parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{c}"><title>{hand} iter {i}: {ok}/{n}</title></circle>')
    parts.append('</svg>')
    return ''.join(parts)


def pct(ok, n):
    return f'{ok}/{n} ({100 * ok / n:.0f}%)' if n else '-'


def render(roots):
    runs = scan(roots)
    root = ' + '.join(f'{k}={v}' for k, v in roots.items())
    now = time.strftime('%m-%d %H:%M:%S', time.localtime())
    h = [f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>HandsOn 스크립트 수집</title><style>
body{{font-family:system-ui,'Noto Sans KR',sans-serif;margin:18px;color:#222;background:#fafafa}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:16px;margin:22px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;background:#fff}} td,th{{border:1px solid #ddd;padding:4px 8px;text-align:center}}
th{{background:#f0f0f0}} .sub{{color:#777;font-size:12px}} .chart .grid{{stroke:#eee}} .chart .ax{{font-size:10px;fill:#888}}
.done{{background:#e6f4ea;font-weight:bold}} .imgs img{{height:150px;margin:2px;border:1px solid #ccc}}
.box{{display:inline-block;vertical-align:top;margin-right:24px}} code{{font-size:12px}}
.legend span{{display:inline-block;width:10px;height:10px;margin:0 4px 0 10px}}
</style></head><body><h1>HandsOn Wuji2·Sharpa 스크립트 수집 진행</h1>
<div class="sub">갱신 {now} (20초마다 자동 새로고침) · 루트 <code>{html.escape(root)}</code></div>''']

    # summary table
    h.append('<h2>요약</h2><table><tr><th>태스크</th>')
    for hand in HANDS:
        h.append(f'<th>{hand} 단계</th><th>{hand} 최고 성공률</th><th>{hand} 최근 반복</th><th>{hand} 모은 데모/{TARGET}</th>')
    h.append('</tr>')
    for t in TASKS:
        h.append(f'<tr><td style="text-align:left">{t} <span class="sub">{TASK_NAMES[t][4:]}</span></td>')
        for hand in HANDS:
            rs = runs.get((t, hand), [])
            its = [r for r in rs if r['kind'] == 'iter' and r['n']]
            col = [r for r in rs if r['kind'] == 'collect']
            kept = sum(r['ok'] for r in col)
            stage = '완료' if kept >= TARGET else '수집' if col else '스킬 개발' if rs else '대기'
            best = max(its, key=lambda r: (r['ok'] / r['n'], r['n'])) if its else None
            last = its[-1] if its else None
            cls = ' class="done"' if kept >= TARGET else ''
            h.append(f'<td>{stage}</td><td>{pct(best["ok"], best["n"]) if best else "-"}'
                     f'{"<br><span class=sub>반복 %s</span>" % best["iteration"] if best else ""}</td>'
                     f'<td>{("반복 %s: " % last["iteration"]) + pct(last["ok"], last["n"]) if last else "-"}</td>'
                     f'<td{cls}>{kept}/{TARGET}</td>')
        h.append('</tr>')
    h.append('</table>')

    # per task detail
    for t in TASKS:
        keys = [(t, hand) for hand in HANDS if runs.get((t, hand))]
        if not keys:
            continue
        h.append(f'<h2>{TASK_NAMES[t]}</h2>')
        series = {hand: [(r['iteration'], r['ok'], r['n']) for r in runs[(t, hand)]
                         if r['kind'] == 'iter' and r['n'] and r['iteration']] for _, hand in keys}
        h.append('<div class="box"><div class="sub">반복별 성공률 (점에 마우스: 성공 수/전체)'
                 '<span class="legend">' + ''.join(f'<span style="background:{COLORS[hd]}"></span>{hd}' for hd in series) +
                 '</span></div>' + svg_curve(series) + '</div>')
        for _, hand in keys:
            rs = runs[(t, hand)]
            last = rs[-1]
            fails = collections.Counter()
            for r in last['rows']:
                if not r.get('success'):
                    fails[f"{r.get('failure', '?')} @ {r.get('last_phase', '?')}"] += 1
            h.append(f'<div class="box"><b style="color:{COLORS.get(hand)}">{hand}</b> '
                     f'<span class="sub">최근 실행 {html.escape(last["name"])} · {pct(last["ok"], last["n"])}</span>'
                     '<table><tr><th>실패 원인 @ 마지막 단계</th><th>수</th></tr>')
            for k, v in fails.most_common(8):
                h.append(f'<tr><td style="text-align:left">{html.escape(k)}</td><td>{v}</td></tr>')
            if not fails:
                h.append('<tr><td colspan=2>-</td></tr>')
            h.append('</table>')
            h.append('<table style="margin-top:6px"><tr><th>실행</th><th>성공</th><th>시각</th></tr>')
            for r in rs[-8:]:
                h.append(f'<tr><td style="text-align:left">{html.escape(r["name"])}</td><td>{pct(r["ok"], r["n"])}</td>'
                         f'<td>{time.strftime("%m-%d %H:%M", time.localtime(r["mtime"]))}</td></tr>')
            h.append('</table></div>')
        # Wuji1 author reference frames (scripted_collect/<task>/reference/ref_<event>_main.png)
        refs = sorted(p for d in roots.values() for p in glob.glob(os.path.join(d, t, 'reference', '*main*.png')))[:8]
        if refs:
            h.append('<div class="sub" style="margin-top:8px">Wuji1 저자 영상 기준 장면</div><div class="imgs">')
            for p in refs:
                u = to_url(p)
                h.append(f'<a href="{u}" target="_blank" title="{html.escape(p)}"><img src="{u}"></a>')
            h.append('</div>')
        # images: newest main-camera PNGs of the latest run per hand, success episodes first
        h.append('<div class="sub" style="margin-top:8px">최근 롤아웃 장면</div><div class="imgs">')
        for _, hand in keys:
            last = runs[(t, hand)][-1]
            pngs = sorted(glob.glob(os.path.join(last['dir'], '**', '*main*.png'), recursive=True)
                          + glob.glob(os.path.join(last['dir'], '**', '*compare*.png'), recursive=True),
                          key=os.path.getmtime, reverse=True)[:6]
            for p in pngs:
                u = to_url(p)
                h.append(f'<a href="{u}" target="_blank" title="{html.escape(p)}"><img src="{u}"></a>')
        h.append('</div>')

    # resources
    h.append('<h2>자원</h2><table><tr><th>GPU</th><th>이름</th><th>사용률 %</th><th>메모리 MiB</th></tr>')
    for g in gpu_info():
        h.append(f'<tr><td>{g[0]}</td><td>{html.escape(g[1])}</td><td>{g[2] if len(g) > 2 else ""}</td>'
                 f'<td>{g[3] if len(g) > 3 else ""} / {g[4] if len(g) > 4 else ""}</td></tr>')
    h.append('</table><div class="sub" style="margin-top:6px">돌고 있는 스크립트 프로세스</div><pre style="font-size:11px">')
    h.append(html.escape('\n'.join(procs()) or '(없음)'))
    h.append('</pre></body></html>')
    return ''.join(h)


class Handler(BaseHTTPRequestHandler):
    roots = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == '/file':
            q = urllib.parse.parse_qs(url.query)
            base = self.roots.get(q.get('r', [next(iter(self.roots))])[0])
            rel = q.get('p', [''])[0]
            path = os.path.realpath(os.path.join(base or '/nonexistent', rel))
            if not base or not path.startswith(os.path.realpath(base) + os.sep) or not path.endswith('.png') or not os.path.isfile(path):
                self.send_error(404)
                return
            data = open(path, 'rb').read()
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if url.path not in ('/', '/index.html'):
            self.send_error(404)
            return
        body = render(self.roots).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', action='append', default=[])
    ap.add_argument('--gpu', action='append', default=[])
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='0.0.0.0')
    a = ap.parse_args()
    for i, item in enumerate(a.root or [default_root()]):
        name, _, d = item.partition('=') if '=' in item else (f'r{i}', '', item)
        ROOTS[name] = d
    for item in a.gpu:
        name, _, cmd = item.partition('=')
        GPU_CMDS[name] = cmd
    Handler.roots = ROOTS
    print(f'DASHBOARD READY http://{a.host}:{a.port}/ roots={ROOTS}', flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
