"""Table 1: Synchronous or Progressive Chunk Guidance on BEAT2 speaker 2."""
import argparse
import json
import os
from pathlib import Path
import random


def main():
    global Vocab
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schedule', choices=('synchronous', 'progressive'), required=True)
    parser.add_argument('--assets', type=Path, default=Path('.'), help='GestureLSM data/checkpoint directory')
    parser.add_argument('--checkpoint', type=Path, default=Path('ckpt/new_540_diffusion.bin'))
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    output = (args.out / args.schedule).resolve()
    output.mkdir(parents=True, exist_ok=True)
    assets = args.assets.resolve()
    checkpoint = (assets / args.checkpoint).resolve()
    os.chdir(assets)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

    import librosa
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from dataloaders.build_vocab import Vocab  # noqa: F401: legacy vocab pickle
    from dataloaders.beat_sep_lower import CustomDataset
    from dataloaders.data_tools import FIDCalculator
    from models.motion_representation import VAESKConv
    from runtime import Runtime
    from utils import metric, other_tools, rotation_conversions as rc
    from types import SimpleNamespace

    cfg = OmegaConf.load(Path(__file__).resolve().parent / 'configs/evaluation.yaml')
    cfg.control_eval.chunk_delay = 0 if args.schedule == 'synchronous' else 1
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    data = CustomDataset(cfg.data, 'test')
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0)
    evaluator = VAESKConv(SimpleNamespace(vae_layer=4, vae_length=240, vae_test_dim=330,
        variational=False, data_path_1=cfg.data.data_path_1, vae_grow=[1, 1, 2, 1])).cuda().eval()
    other_tools.load_checkpoints(evaluator,
        str(Path(cfg.data.data_path) / 'weights/AESKConv_240_100.bin'), 'VAESKConv')
    runtime = Runtime(cfg, checkpoint)
    alignment = metric.alignment(0.3, 7, data.avg_vel,
        upper_body=[3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21])
    diversity = metric.L1div()
    latents_generated, latents_gt, records = [], [], []
    beat_sum = beat_frames = error_sum = point_count = failed_points = failed_chunks = chunk_count = 0
    # One distinct joint-density setting per test recording, as in Table 1.
    groups = [('left_wrist', (20,)), ('right_wrist', (21,)),
              ('left_elbow', (18,)), ('right_elbow', (19,))]
    settings = [(name, joints, density) for density in (1, 2, 5) for name, joints in groups]
    settings += [('all', (20, 21, 18, 19), density) for density in (1, 2, 5)]
    if len(data) != len(settings):
        raise ValueError(f'Table 1 expects 15 speaker-2 test recordings, found {len(data)}')
    OmegaConf.save(cfg, output / 'config.yaml')
    with torch.no_grad():
        for index, batch in enumerate(tqdm(loader, desc=args.schedule)):
            name, joints, density = settings[index]
            setting = dict(name=f'{name}/density_{density}', joints=joints, density=density, space='absolute')
            loaded = runtime._load_data(batch)
            result = runtime._g_test(loaded, setting, np.random.default_rng(cfg.seed + index))
            generated, target = result['rec_pose'], result['tar_pose']
            n = generated.shape[1]
            count = n - n % cfg.vae_test_len
            latents_generated.append(evaluator.map2latent(generated[:, :count]).reshape(-1, 240).cpu().numpy())
            latents_gt.append(evaluator.map2latent(target[:, :count]).reshape(-1, 240).cpu().numpy())
            pose = rc.matrix_to_axis_angle(rc.rotation_6d_to_matrix(generated.reshape(-1, 55, 6))).reshape(-1, 165)
            trans = result['rec_trans'].reshape(-1, 3)
            betas = result['tar_beta'].reshape(-1, 300)
            local_joints = runtime._axis_angle_to_smplx_joints(
                pose[None], torch.zeros_like(trans)[None], betas[None])[:, :, :55]
            world_joints = local_joints + trans[None, :, None]
            joints_local = local_joints.cpu().numpy()[0].reshape(n, 165)
            diversity.run(joints_local.copy())
            control = metric.calculate_control_error_metrics(
                world_joints, result['control_hint'], result['control_mask'], threshold_m=0.1,
                chunk_length=128, chunk_step=112, chunk_seed_frames=16)
            active_points, active_chunks = control['active_points'], control['active_chunks']
            error_sum += control['avg_err_cm'] * active_points
            failed_points += control['loc_err_10cm'] * active_points
            failed_chunks += control['traj_err_10cm'] * active_chunks
            point_count += active_points
            chunk_count += active_chunks
            recording = str(data.selected_file.iloc[index]['id'])
            audio, sr = librosa.load(str(Path(cfg.data.data_path) / 'wave16k' / (recording + '.wav')))
            audio = librosa.resample(audio, orig_sr=sr, target_sr=cfg.data.audio_sr)
            offset = int(60 * cfg.data.audio_sr / cfg.data.pose_fps)
            onsets = alignment.load_audio(audio[:int(cfg.data.audio_sr / cfg.data.pose_fps * n)],
                offset, len(audio) - offset, True)
            beats = alignment.load_pose(joints_local, 60, n - 60, 30, True)
            beat_sum += alignment.calculate_align(onsets, beats, 30) * (n - 120)
            beat_frames += n - 120
            records.append(dict(recording=recording, setting=setting, frames=n, control=control))
    metrics = dict(
        fgd=float(FIDCalculator.frechet_distance(np.concatenate(latents_generated), np.concatenate(latents_gt))),
        bc=float(beat_sum / beat_frames), diversity=float(diversity.avg()),
        traj_error=float(failed_chunks / chunk_count), loc_error=float(failed_points / point_count),
        avg_error_cm=float(error_sum / point_count))
    (output / 'metrics.json').write_text(json.dumps(dict(schedule=args.schedule, metrics=metrics, recordings=records), indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
