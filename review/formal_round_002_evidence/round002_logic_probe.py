from __future__ import annotations
from pathlib import Path
import dataclasses,hashlib,json,struct,sys
WORK=Path(__file__).resolve().parent
SNAP=WORK/"round002_snapshot"
sys.path.insert(0,str(SNAP/"src"))
from nexarm_transfer import protocol as P
from nexarm_transfer.state_validity import StateValidator
from nexarm_transfer.command_guard import CommandGuard,JointLimits

FIX=WORK/"round002_logic_fixtures";FIX.mkdir(exist_ok=True)
names=[f"j{i}" for i in range(6)]
def guard(ns=names):return CommandGuard([JointLimits(n,1000,3000,True) for n in ns])
def short(raw):
    payload=struct.pack("<6h",*raw);head=bytes([P.SYSTEM_ID,len(payload)+2,P.CMD_READ_POS])
    return P.HEADER+head+payload+bytes([P.full_checksum(head)])
fixture=FIX/"serial_capture_fixture_2026A.bin"
noncollision=short([2048]*5+[2000])
fixture.write_bytes(noncollision)
policy=P.LegacyChecksumPolicy("fixture-fw-2026A","leader",str(fixture),hashlib.sha256(noncollision).hexdigest(),True)
result={"scope":"Frozen round-2 modules, synthetic in-memory packets and timestamps. Fixture is NOT real firmware evidence.","policy_checks":{},"protocol_chain":{},"time_chain":{},"first_round_regressions":{}}

for label,path,digest,fw in [
    ("nonexistent",FIX/"absent.bin","a"*64,"fixture-fw-2026A"),
    ("mismatched_hash",fixture,"a"*64,"fixture-fw-2026A"),
    ("placeholder_firmware",fixture,hashlib.sha256(noncollision).hexdigest(),"test")]:
    try:P.LegacyChecksumPolicy(fw,"leader",str(path),digest,True)
    except Exception as e:result["policy_checks"][label]={"rejected":True,"type":type(e).__name__}
    else:result["policy_checks"][label]={"rejected":False}
result["policy_checks"]["default_reject"]=str(P.parse_position_reply(noncollision)[1])
result["policy_checks"]["role_mismatch_reject"]=str(P.parse_position_reply(noncollision,legacy=policy,device_role="follower")[1])

v=StateValidator(names)
initial=v.update([2000]*6,now=100.0)
g=guard();g.seed_from_sample(initial,100.0)
decoded,err=P.parse_position_reply(noncollision,legacy=policy,device_role="leader")
weak=v.update(decoded.raw,now=100.01,integrity=decoded.integrity)
blocked=g.guard_sample([2200]*6,weak,100.01)
result["protocol_chain"]["ordinary_legacy"]={"integrity":decoded.integrity,"trusted":decoded.trusted,"state_motion_ok":weak.motion_ok,"state_training_ok":weak.training_ok,"values":weak.values(),"last_valid_times":[j.last_valid_time for j in weak.joints],"guard_sent":blocked.sent,"guard_rejection":blocked.rejected_reason}

collision=bytearray(noncollision);collision[5]^=1
assert (sum(collision[5:-1])&255)==0
for role in ["leader","follower"]:
    d,e=P.parse_position_reply(bytes(collision),legacy=policy,device_role=role)
    sv=StateValidator(names);sample=sv.update(d.raw,now=200.0,integrity=d.integrity)
    gg=guard();seed=gg.seed_from_sample(sample,200.0);out=gg.guard_sample([2200]*6,sample,200.0)
    result["protocol_chain"][f"short_full_checksum_collision_{role}"]={"mutated_payload":list(d.raw),"error":str(e) if e else None,"integrity":d.integrity,"trusted":d.trusted,"all_valid":sample.all_valid,"motion_ok":sample.motion_ok,"training_ok":sample.training_ok,"seed_accepted":seed.accepted,"guard_sent":out.sent,"guard_rejection":out.rejected_reason}

ns=["a","b"];sv=StateValidator(ns);old=sv.update([2000,2000],now=100.0);gg=guard(ns);gg.seed_from_sample(old,100.0)
mixed=sv.update([None,2100],now=100.1)
out=gg.guard_sample([2200,2200],mixed,100.05)
result["time_chain"]["query_before_latest_measurement"]={"sample_t":mixed.t,"now":100.05,"last_valid_times":[j.last_valid_time for j in mixed.joints],"age_s":mixed.age_s(100.05),"sample_motion_ok":mixed.motion_ok,"guard_sent":out.sent,"guard_rejection":out.rejected_reason}
# Correct paths remain rejected or conservative.
for label,age in [("nan",float("nan")),("negative",-1.0),("negative_inf",-float("inf"))]:
    gg=guard(["j"]);gg.reset([2000]);r=gg.guard([2100],age,True)
    result["first_round_regressions"][label]={"sent":r.sent,"rejection":r.rejected_reason}
for label,seed in [("no_seed",None),("outside_limits",[100]),("wrong_dimension",[])]:
    gg=guard(["j"]);seed_result=gg.reset(seed);r=gg.guard([2000],0,True)
    result["first_round_regressions"][label]={"seed_result":dataclasses.asdict(seed_result),"sent":r.sent,"rejection":r.rejected_reason}
sv=StateValidator(["j"]);sv.update([2000],now=100.0);bad=sv.update([2100],now=99.0);later=sv.update([None],now=100.01)
result["time_chain"]["update_clock_rollback_rejected"]={"clock_ok":bad.clock_ok,"motion_ok":bad.motion_ok,"later_value":later.values(),"last_valid_times":[j.last_valid_time for j in later.joints]}
sv.reset();after=sv.update([None],now=100.02)
result["time_chain"]["state_reset_clears_cache"]={"usable":after.usable,"values":after.values(),"last_valid_times":[j.last_valid_time for j in after.joints]}
(WORK/"round002_logic_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))

