"""Round19: replay only FR18-01 causal controls and the adjacent fixed clock/read boundaries; no devices."""
import dataclasses
import hashlib
import json
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parent
S = W / 'software_round019_snapshot'
sys.path.insert(0, str(S / 'src'))
from nexarm_transfer.capture import CaptureManager, Frame, FakeFrameSource, ScheduledFrame
from nexarm_transfer.fake_bus import FakeClock
import nexarm_transfer.capture as imported_capture

MODE = {'width': 640, 'height': 480, 'fps': 20, 'pixel_format': 'rgb8'}

def safe(v):
    if dataclasses.is_dataclass(v): return safe(dataclasses.asdict(v))
    if isinstance(v, dict): return {k: safe(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [safe(x) for x in v]
    return v

def choose(role, modes): return modes[0]

class Source:
    """Independent strict no-flush queue; open/close do not silently empty it."""
    identity = 'independent-camera'
    role = 'camera'
    def __init__(self): self.q = []; self.opened = False; self.calls = []; self.read_hook = None
    def enumerate_modes(self): self.calls.append('enumerate'); return [dict(MODE)]
    def open(self, mode): self.calls.append('open'); self.opened = True
    def close(self): self.calls.append('close'); self.opened = False
    def read(self):
        assert self.opened
        self.calls.append('read')
        fr = self.q.pop(0) if self.q else None
        if self.read_hook is not None:
            hook, self.read_hook = self.read_hook, None
            hook()
        return fr

class DrainingSource(Source):
    def flush(self): self.calls.append('flush'); self.q.clear()

def manager(src, clk):
    m = CaptureManager([src], {'solo': ['camera']}, clock=clk, wall_clock=lambda: 1000.)
    m.open_all(choose)
    return m

def bundle(m, c): return m.select_for_tick(c(), .05, .05)

def inspect(m, c, poll_result):
    return safe({'clock': c(), 'poll': poll_result, 'latest': m.latest, 'selection': bundle(m, c),
                 'stats': m.report()['sources'], 'events': m.events})

r = {'scope': __doc__, 'imported_capture': str(pathlib.Path(imported_capture.__file__).resolve()),
     'capture_sha256': hashlib.sha256(pathlib.Path(imported_capture.__file__).read_bytes()).hexdigest(),
     'python': sys.version, 'equal_boundary': {}, 'adjacent_regressions': {}}
assert pathlib.Path(imported_capture.__file__).resolve() == (S / 'src/nexarm_transfer/capture.py').resolve()

# Original independent no-flush old stamped queue. All boundary calls use clock100.
c = FakeClock(100.); src = Source(); m = manager(src, c)
src.q.append(Frame(0, 'queued-in-session-1', 100., 100.))
m.close_all(); m.open_all(choose)
x = inspect(m, c, m.poll()); r['equal_boundary']['no_flush_stamped'] = x
assert c() == 100. and not x['selection']['complete']
assert x['poll']['camera'] is None and x['latest']['camera'] is None
assert x['stats']['camera']['frames'] == 0 and x['stats']['camera']['pre_session_stamp_rejected'] == 1
# The adjacent normal no-flush driver-stamped path still works when the stamp proves after-open arrival.
c.t = 100.01; src.q.append(Frame(0, 'after-open', 100.01, 100.01))
x = inspect(m, c, m.poll()); r['equal_boundary']['no_flush_strictly_later_control'] = x
assert x['selection']['complete'] and x['selection']['sources']['camera']['frame']['payload'] == 'after-open'

# Unmodified author fake: a scheduled old frame is readable at100 before close/reopen100.
# Then extend a truly new frame after flush, also at100. Never advance time to fix equality.
for label, stamp in [('driver_stamped', 'auto'), ('unstamped', None)]:
    c = FakeClock(99.)
    src = FakeFrameSource('author-camera', 'camera', [MODE],
        [ScheduledFrame(100., 0, 100., 'queued-in-session-1', host_stamp=stamp)], c)
    m = manager(src, c); c.t = 100.; m.close_all(); m.open_all(choose)
    old = inspect(m, c, m.poll())
    assert c() == 100. and not old['selection']['complete'] and old['poll']['camera'] is None
    assert old['latest']['camera'] is None and old['stats']['camera']['frames'] == 0
    assert src.calls.count('flush') == 2
    src.extend([ScheduledFrame(100., 0, 100., 'new-after-flush-at-same-clock', host_stamp=stamp)])
    new = inspect(m, c, m.poll())
    e = new['selection']['sources']['camera']
    assert c() == 100. and new['selection']['complete'] and e['age_s'] == 0.
    assert e['frame']['payload'] == 'new-after-flush-at-same-clock' and e['frame']['session_id'] == 2
    assert e['queue_isolation'] == 'verified' and new['stats']['camera']['frames'] == 1
    r['equal_boundary']['author_fake_' + label] = {'old': old, 'new': new, 'calls': list(src.calls)}

# Independent queue implementation establishes causal ordering without using schedule comparisons.
c = FakeClock(100.); src = DrainingSource(); m = manager(src, c)
src.q.append(Frame(0, 'old-before-flush', None, None)); m.close_all(); m.open_all(choose)
old = inspect(m, c, m.poll()); src.q.append(Frame(0, 'new-after-flush', None, None))
new = inspect(m, c, m.poll())
r['equal_boundary']['independent_actual_drain'] = {'old': old, 'new': new, 'calls': list(src.calls)}
assert c() == 100. and not old['selection']['complete'] and new['selection']['complete']

# No stamp/no flush remains a diagnostic frame, never a qualified bundle.
c = FakeClock(100.); src = Source(); m = manager(src, c)
src.q.append(Frame(0, 'diagnostic-only', None, None)); x = inspect(m, c, m.poll())
r['equal_boundary']['no_flush_unstamped'] = x
assert not x['selection']['complete'] and x['selection']['sources']['camera']['queue_isolation'] == 'unverified'
assert x['selection']['sources']['camera']['frame']['payload'] == 'diagnostic-only'

# Test the author fake's raw flush/read endpoints separately from manager selection.
c = FakeClock(100.)
src = FakeFrameSource('author-boundary', 'camera', [MODE],
    [ScheduledFrame(t, i, None, payload=p) for i, (t, p) in enumerate([(99.99, 'below'), (100., 'equal'), (100.01, 'above')])], c)
src.enumerate_modes(); src.open(MODE); src.flush(); immediate = src.read()
c.t = 100.01; later = src.read(); exhausted = src.read()
r['equal_boundary']['below_equal_above'] = safe({'at100': immediate, 'at100_01': later, 'after_last': exhausted})
assert immediate is None and later.payload == 'above' and exhausted is None
src.close()

# Exact adjacent Round15/18 cases: clock high-water and a read spanning close/reopen.
c = FakeClock(98.); src = Source(); m = manager(src, c); c.t = 100.
src.q.append(Frame(0, 'one-second-old', 99., 99.)); m.poll(); c.t = 99.01
try: bundle(m, c)
except RuntimeError as e: r['adjacent_regressions']['rollback'] = {'exception': type(e).__name__, 'message': str(e)}
else: raise AssertionError('clock rollback was accepted')
c = FakeClock(100.); src = Source(); m = manager(src, c)
src.q.append(Frame(0, 'old-read', 100., 100.))
def restart():
    m.close_all(); c.t = 100.01; m.open_all(choose)
src.read_hook = restart
x = inspect(m, c, m.poll(max_frames_per_source=1)); r['adjacent_regressions']['cross_session_read'] = x
assert not x['selection']['complete'] and x['latest']['camera'] is None
assert x['stats']['camera']['cross_session_read_discarded'] == 1

r['assertions_passed'] = True
(W / 'software_round019_independent_results.json').write_text(json.dumps(r, indent=2, allow_nan=False), encoding='utf-8')
print(json.dumps({'assertions_passed': True, 'old_no_flush_complete': r['equal_boundary']['no_flush_stamped']['selection']['complete'],
    'author_fake_old_new': {k: [r['equal_boundary'][k]['old']['selection']['complete'], r['equal_boundary'][k]['new']['selection']['complete']]
                            for k in ['author_fake_driver_stamped', 'author_fake_unstamped']},
    'independent_drain_old_new': [old['selection']['complete'], new['selection']['complete']],
    'rollback': r['adjacent_regressions']['rollback'],
    'cross_session_complete': x['selection']['complete']}, indent=2))
