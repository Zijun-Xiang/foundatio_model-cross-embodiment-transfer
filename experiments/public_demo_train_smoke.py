"""Bounded SO100 real-demonstration fine-tuning diagnostic, never robot control.

Uses a pinned three-episode subset. Episodes 0/1 train; episode 10 is held out
from THIS run, not necessarily from base-model pretraining. No task-success or
NexArm transfer claim follows from these losses.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['WANDB_MODE'] = 'disabled'
ROOT = Path(__file__).resolve().parents[1]
MODEL_REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        raise ValueError('Bounded diagnostic only: 1..100 steps')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    report = {'ok': False, 'scope': 'Real SO100 demonstration source-domain training diagnostic, NOT NexArm transfer or task success',
              'real_dataset': True, 'hardware_connected': False, 'steps_requested': args.steps}
    try:
        import av
        import numpy as np
        import pyarrow.parquet as pq
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file, load_model
        from lerobot.configs import PreTrainedConfig
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

        audit_path = ROOT/'references/public_dataset_audit/svla_so100_pickplace_subset.json'
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        source = ROOT/audit['subset_root']
        for entry in audit['files']:
            p = source/entry['path']
            if p.stat().st_size != entry['bytes'] or digest(p) != entry['sha256']:
                raise RuntimeError('Source file integrity failure: ' + entry['path'])
        if audit['train_episodes'] != [0, 1] or audit['diagnostic_holdout_episodes'] != [10]:
            raise RuntimeError('Unexpected episode split')
        info = json.loads((source/'meta/info.json').read_text())
        tasks = [json.loads(line) for line in (source/'meta/tasks.jsonl').read_text().splitlines()]
        if info['fps'] != 30 or info['robot_type'] != 'so100' or len(tasks) != 1:
            raise RuntimeError('Unexpected source schema')
        episodes = {}
        for ep in audit['episodes']:
            t = pq.read_table(source/f'data/chunk-000/episode_{ep:06d}.parquet').to_pydict()
            n = len(t['index'])
            if t['frame_index'] != list(range(n)) or set(t['episode_index']) != {ep} or set(t['task_index']) != {tasks[0]['task_index']}:
                raise RuntimeError('Row/episode/task identity mismatch')
            if not np.allclose(t['timestamp'], np.arange(n)/30, atol=1e-5, rtol=0):
                raise RuntimeError('Source timestamps not on the expected frame clock')
            for key in ['observation.state', 'action']:
                t[key] = np.asarray(t[key], dtype=np.float32)
                if t[key].shape != (n, 6) or not np.isfinite(t[key]).all():
                    raise RuntimeError('Invalid source state/action')
            episodes[ep] = t
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for this bounded run')
        torch.manual_seed(20261129)
        model_path = Path(snapshot_download('lerobot/smolvla_base', revision=MODEL_REVISION,
                                           allow_patterns=['*.json', '*.safetensors'], local_files_only=True))
        cfg = PreTrainedConfig.from_pretrained(model_path)
        cfg.device = 'cuda'
        cfg.push_to_hub = False
        cfg.input_features = {
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            'observation.images.camera1': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
            'observation.images.camera2': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        }
        cfg.output_features = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
        cfg.empty_cameras = 0
        chunk = cfg.chunk_size
        stats = {}
        serial_stats = {}
        for key in ['observation.state', 'action']:
            values = np.concatenate([episodes[ep][key] for ep in [0, 1]]).astype(np.float64)
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=0)
            if not np.isfinite(std).all() or np.any(std <= 1e-8):
                raise RuntimeError('Degenerate training statistics')
            stats[key] = {'mean': torch.tensor(mean, dtype=torch.float32), 'std': torch.tensor(std, dtype=torch.float32)}
            serial_stats[key] = {'mean': mean.tolist(), 'std': std.tolist(), 'count': len(values)}
        rng = np.random.default_rng(20261129)
        plan = [{'episode': [0, 1][i % 2], 'frame': int(rng.integers(0, len(episodes[[0, 1][i % 2]]['index'])-chunk+1))} for i in range(args.steps)]
        evaluation = [{'episode': 10, 'frame': f} for f in [0, 150, len(episodes[10]['index'])-chunk]]
        wanted = {ep: {p['frame'] for p in plan+evaluation if p['episode'] == ep} for ep in audit['episodes']}
        images = {}
        video_checks = []
        for ep, indices in wanted.items():
            for camera in ['top', 'wrist']:
                relative = f'videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4'
                count, max_time_error = 0, 0.0
                with av.open(str(source/relative)) as container:
                    for index, frame in enumerate(container.decode(video=0)):
                        if frame.time is None:
                            raise RuntimeError('Video frame missing presentation time')
                        max_time_error = max(max_time_error, abs(float(frame.time)-index/30))
                        if index in indices:
                            rgb = frame.to_ndarray(format='rgb24')
                            if rgb.shape != (480, 640, 3):
                                raise RuntimeError('Unexpected decoded image size')
                            images[(ep, index, camera)] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()/255
                        count += 1
                if count != len(episodes[ep]['index']) or max_time_error > .5/30:
                    raise RuntimeError('Video/table synchronization mismatch')
                video_checks.append({'path': relative, 'frames': count, 'max_pts_error_s': max_time_error})
        plan_record = {'train_episodes': [0, 1], 'holdout_episodes': [10], 'train_plan': plan,
                       'eval_plan': evaluation, 'action_chunk_length': chunk, 'chunk_policy': 'all chunks remain inside one episode; no terminal padding',
                       'camera_mapping': {'top': 'camera1', 'wrist': 'camera2'}, 'task': tasks[0]['task'],
                       'joint_names_in_source_order': info['features']['action']['names'],
                       'joint_units': 'source-native recorded values; no inferred NexArm units or control conversion',
                       'source_audit_sha256': digest(audit_path), 'video_checks': video_checks}
        (out/'data_plan.json').write_text(json.dumps(plan_record, indent=2)+'\n', encoding='utf-8')
        (out/'train_statistics.json').write_text(json.dumps(serial_stats, indent=2)+'\n', encoding='utf-8')
        pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats)

        def batch_for(item):
            ep, idx = item['episode'], item['frame']
            raw = {'observation.state': torch.from_numpy(episodes[ep]['observation.state'][idx:idx+1].copy()),
                   'action': torch.from_numpy(episodes[ep]['action'][idx:idx+chunk].copy())[None],
                   'action_is_pad': torch.zeros(1, chunk, dtype=torch.bool), 'task': [tasks[0]['task']]}
            for cam, key in [('top', 'camera1'), ('wrist', 'camera2')]:
                raw['observation.images.'+key] = images[(ep, idx, cam)][None]
            result = pre(raw)
            if result['action'].shape != (1, chunk, 6):
                raise RuntimeError('Unexpected processed action shape')
            return result

        policy = SmolVLAPolicy.from_pretrained(model_path, config=cfg)
        load_model(policy, str(model_path/'model.safetensors'), strict=True, device='cuda')
        trainable = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        for _, p in trainable:
            p.data = p.data.float()
        optimizer = torch.optim.AdamW([p for _, p in trainable], lr=1e-5, weight_decay=0)
        optimizer.param_groups[0]['param_names'] = [n for n, _ in trainable]
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler('cuda', enabled=amp == torch.float16)

        def tensor_hash(p):
            return hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

        before = {n: tensor_hash(p) for n, p in policy.named_parameters()}
        eval_gen = torch.Generator(device='cuda').manual_seed(1292026)
        eval_noise = [torch.randn(1, chunk, cfg.max_action_dim, generator=eval_gen, device='cuda') for _ in evaluation]
        eval_times = [torch.tensor([t], device='cuda') for t in [.2, .5, .8]]

        def evaluate():
            policy.eval()
            values = []
            with torch.no_grad(), torch.autocast('cuda', dtype=amp):
                for item, noise, t in zip(evaluation, eval_noise, eval_times):
                    loss, _ = policy(batch_for(item), noise=noise, time=t)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite evaluation loss')
                    values.append(float(loss))
            return values

        eval_before = evaluate()
        policy.train()
        logs = []
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for index, item in enumerate(plan, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp):
                loss, _ = policy(batch_for(item))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 10, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            entry = {'step': index, **item, 'loss': float(loss.detach()), 'grad_norm_before_clip': float(grad)}
            logs.append(entry)
            print(json.dumps(entry), flush=True)
        training_seconds = time.perf_counter()-start
        eval_after = evaluate()
        changed = [n for n, p in policy.named_parameters() if tensor_hash(p) != before[n]]
        frozen_changed = [n for n, p in policy.named_parameters() if not p.requires_grad and n in changed]
        if frozen_changed or not changed:
            raise RuntimeError('Unexpected parameter-update set')
        ckpt = out/'checkpoint'
        policy.save_pretrained(ckpt)
        pre.save_pretrained(ckpt)
        post.save_pretrained(ckpt)
        torch.save({'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'step': args.steps,
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, out/'optimizer.pt')
        torch.save({'noise': [x.cpu() for x in eval_noise], 'time': [x.cpu() for x in eval_times]}, out/'fixed_evaluation_noise.pt')
        saved = load_file(str(ckpt/'model.safetensors'))
        current = policy.state_dict()
        if set(saved) != set(current):
            raise RuntimeError('Saved tensor keys differ')
        for name, v in saved.items():
            if v.dtype != current[name].dtype or not torch.equal(v, current[name].detach().cpu()):
                raise RuntimeError('Saved model mismatch: ' + name)
        report.update(ok=True, model_revision=MODEL_REVISION, dataset_revision=audit['revision'],
                      lerobot_source='vendor/lerobot-nexarm pinned project checkout', torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(0), amp_dtype=str(amp), input_state_dim=6, action_dim=6,
                      train_episodes=[0, 1], diagnostic_holdout_episodes=[10], normalization_rows=serial_stats['action']['count'],
                      cameras=['top', 'wrist'], logged_steps=logs, train_seconds=training_seconds,
                      evaluation_fixed_noise_before=eval_before, evaluation_fixed_noise_after=eval_after,
                      peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                      trainable_tensors=len(trainable), changed_trainable_tensors=len(changed), frozen_tensors_changed=frozen_changed,
                      saved_tensor_count=len(saved), saved_tensors_exact=True,
                      actual_optimizer={'name': 'AdamW', 'lr': 1e-5, 'weight_decay': 0, 'betas': [0.9, 0.999]},
                      source_audit_sha256=digest(audit_path), source_integrity_rechecked=True,
                      limitations=['20-step-scale optimizer diagnostic on two source episodes, not a converged policy',
                                   'Three fixed-noise losses on one held-out episode are not task success or generalization',
                                   'No exclusion claim against base-model pretraining data',
                                   'No NexArm joint/camera mapping, target demonstrations, hardware or simulation policy evaluation',
                                   'Fresh-process checkpoint restore not yet independently reviewed'])
    except Exception:
        report['error'] = traceback.format_exc()
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    manifest = {p.relative_to(out).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                for p in out.rglob('*') if p.is_file() and p.name != 'artifact_manifest.json'}
    (out/'artifact_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
