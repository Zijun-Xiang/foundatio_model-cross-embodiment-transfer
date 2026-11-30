"""Independent public-demo data/stat/PTS/chunk check on the frozen local subset. No network or torch/GPU."""
import hashlib, json, pathlib
import av
import numpy as np
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent; S=W/'public_demo_001_snapshot'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def ah(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
h=read(S/'review/codex_public_demo_handoff_001.json'); au=read(S/h['dataset_audit']); RUN=S/h['run']; D=S/au['subset_root']
info=read(D/'meta/info.json'); plan=read(RUN/'data_plan.json'); st=read(RUN/'train_statistics.json'); rep=read(RUN/'report.json')
rows={}; out={'scope':__doc__,'source':{'repo_id':au['repo_id'],'revision':au['revision'],'license_from_local_README':(D/'README.md').read_text(encoding='utf-8').split('---')[1],
     'file_count':len(au['files']),'bytes':sum(f['bytes'] for f in au['files']),'fps':info['fps'],'robot_type':info['robot_type']},'episodes':{},'statistics':{},'videos':[]}
assert info['fps']==30 and info['robot_type']=='so100' and au['train_episodes']==[0,1] and au['diagnostic_holdout_episodes']==[10]
actual_files={p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file()}
assert actual_files=={f['path'] for f in au['files']}
for ep in [0,1,10]:
    t=pq.read_table(D/f'data/chunk-000/episode_{ep:06d}.parquet').to_pydict(); n=len(t['index'])
    assert t['frame_index']==list(range(n)) and set(t['episode_index'])=={ep} and set(t['task_index'])=={0}
    assert np.allclose(np.asarray(t['timestamp']),np.arange(n)/30,atol=1e-5,rtol=0)
    for k in ['observation.state','action']:
        t[k]=np.asarray(t[k],dtype=np.float32); assert t[k].shape==(n,6) and np.isfinite(t[k]).all()
    rows[ep]=t
    out['episodes'][str(ep)]={'rows':n,'state_shape':list(t['observation.state'].shape),'action_shape':list(t['action'].shape),
        'max_timestamp_error_s':float(np.max(np.abs(np.asarray(t['timestamp'])-np.arange(n)/30))),
        'first_global_index':t['index'][0],'last_global_index':t['index'][-1]}
assert len(rows[0]['index'])+len(rows[1]['index'])==922
for k in ['observation.state','action']:
    a=np.concatenate([rows[e][k] for e in [0,1]]).astype(np.float64)
    all_values=np.concatenate([rows[e][k] for e in [0,1,10]]).astype(np.float64)
    mean,std=a.mean(0),a.std(0,ddof=0)
    diff=max(float(np.abs(mean-st[k]['mean']).max()),float(np.abs(std-st[k]['std']).max()))
    assert diff==0 and st[k]['count']==922 and np.all(std>1e-8)
    out['statistics'][k]={'train_rows':922,'max_abs_diff':diff,'mean':mean.tolist(),'std':std.tolist(),
        'all_including_holdout_mean_diff':float(np.abs(all_values.mean(0)-mean).max())}
chunk=plan['action_chunk_length']; assert chunk==50
rng=np.random.default_rng(20261129)
expected_plan=[{'episode':[0,1][i%2],'frame':int(rng.integers(0,len(rows[[0,1][i%2]]['index'])-chunk+1))} for i in range(20)]
assert plan['train_plan']==expected_plan
assert plan['eval_plan']==[{'episode':10,'frame':f} for f in [0,150,len(rows[10]['index'])-chunk]]
assert [{'episode':x['episode'],'frame':x['frame']} for x in rep['logged_steps']]==expected_plan
assert [x['step'] for x in rep['logged_steps']]==list(range(1,21))
out['chunks']={'train_plan_matches_seed_and_log':True,'chunk_length':chunk,'checked':[]}
for p in plan['train_plan']+plan['eval_plan']:
    ep,fr=p['episode'],p['frame']; assert 0<=fr and fr+chunk<=len(rows[ep]['index'])
    out['chunks']['checked'].append({'episode':ep,'frame':fr,'last_action_frame':fr+49,'rows':chunk,
        'raw_state_sha256':ah(rows[ep]['observation.state'][fr:fr+1]),'raw_action_sha256':ah(rows[ep]['action'][fr:fr+chunk])})
wanted={ep:{p['frame'] for p in plan['train_plan']+plan['eval_plan'] if p['episode']==ep} for ep in rows}
replay=[*plan['eval_plan'],plan['train_plan'][0]]; arrays={}; selected_rgb={}
for ep in rows:
    for camera in ['top','wrist']:
        relative=f'videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4'
        errors=[]; selected=[]; n=0
        with av.open(str(D/relative)) as video:
            for i,fr in enumerate(video.decode(video=0)):
                assert fr.time is not None and i<len(rows[ep]['index'])
                err=abs(float(fr.time)-float(rows[ep]['timestamp'][i])); errors.append(err)
                if i in wanted[ep]:
                    rgb=fr.to_ndarray(format='rgb24'); assert rgb.shape==(480,640,3) and rgb.dtype==np.uint8
                    selected.append({'frame':i,'pts_seconds':float(fr.time),'table_timestamp':rows[ep]['timestamp'][i],'rgb_sha256':ah(rgb)})
                    if any(p['episode']==ep and p['frame']==i for p in replay):selected_rgb[(ep,i,camera)]=rgb
                    if ep==0 and i==plan['train_plan'][0]['frame']:fr.to_image().save(W/f'public_demo_001_{camera}_frame.png')
                n+=1
        assert n==len(rows[ep]['index']) and max(errors)<=1e-5
        out['videos'].append({'path':relative,'frames':n,'max_pts_vs_table_error_s':max(errors),'selected_frames':selected})
for i,p in enumerate(replay):
    ep,fr=p['episode'],p['frame']
    arrays[f'state_{i}']=rows[ep]['observation.state'][fr:fr+1]
    arrays[f'action_{i}']=rows[ep]['action'][fr:fr+chunk][None]
    for camera in ['top','wrist']:arrays[f'{camera}_{i}']=selected_rgb[(ep,fr,camera)]
np.savez_compressed(W/'public_demo_001_replay_inputs.npz',**arrays)
out['replay_inputs']={'items':replay,'first_three':'saved fixed-noise evaluation','fourth':'one optional new diagnostic optimizer step using first original train batch; not an uninterrupted step21 claim',
    'file':'public_demo_001_replay_inputs.npz','sha256':hashlib.sha256((W/'public_demo_001_replay_inputs.npz').read_bytes()).hexdigest(),
    'camera_mapping':{'top':'camera1','wrist':'camera2'},'task':plan['task'],'source_joint_names':plan['joint_names_in_source_order']}
out['ok']=True
(W/'public_demo_001_data_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
print(json.dumps({'ok':True,'rows':{k:v['rows'] for k,v in out['episodes'].items()},'statistics_exact':True,'video_count':len(out['videos']),
 'max_pts_vs_table_error_s':max(v['max_pts_vs_table_error_s'] for v in out['videos']),'chunks_checked':len(out['chunks']['checked'])},indent=2))
