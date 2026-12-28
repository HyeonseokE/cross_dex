"""python -m cross_dex.handson.eval <same options as python -m handson.evaluation>      hand: CROSSHAND_HAND_TYPE, GPU: CROSSHAND_GPU; see judge.py"""
import os
import subprocess
import sys
from types import SimpleNamespace

from handson.evaluation import cli

from . import judge, look, prompt


def main():
    def popen(cmd, **k):                                # the author's CLI starts its worker as `-m handson.evaluation`: keep it with us
        i = cmd.index('handson.evaluation')
        return subprocess.Popen(cmd[:i] + ['cross_dex.handson.eval'] + cmd[i + 1:], **k)
    cli.subprocess = SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
    if '--worker' in sys.argv:
        judge.install()
        look.install_look()
        prompt.install_prompt()
        if os.environ.get('CROSSHAND_GPU'):
            sys.path.append(str(judge.HERE.parent / 'retarget_skill'))
            from envutil import pin_gpu
            pin_gpu()
    cli.main()


if __name__ == '__main__':
    main()
