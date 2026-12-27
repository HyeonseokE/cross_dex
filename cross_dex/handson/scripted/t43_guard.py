"""Start guard: a run whose first episode has not made a step in time ends itself (no signal from outside: on a GPU shared
through MPS a killed process can take its neighbours down). Isaac Sim now and then hangs while it starts.
arm(s): ask the main thread to stop after s seconds; if it does not return to Python, print where every thread stands and
leave the process s + 60 seconds after the start (faulthandler's own C thread, works while the GIL is held). disarm(): first step made."""
import _thread
import faulthandler
import os
import sys
import threading

_t = None


def arm(s=None):
    global _t
    s = float(os.environ.get('T43_START_TIMEOUT', 420) if s is None else s)

    def stop():
        print(f'T43 START GUARD: no first step after {s:.0f} s, the program ends itself', flush=True)
        _thread.interrupt_main()
    _t = threading.Timer(s, stop); _t.daemon = True; _t.start()
    faulthandler.dump_traceback_later(s + 60, exit=True, file=sys.__stderr__)


def disarm():
    global _t
    if _t is not None:
        _t.cancel(); _t = None
        faulthandler.cancel_dump_traceback_later()
