"""Generate the right-index circle example with Progressive Chunk Guidance."""

import argparse
import json
import os
import sys

from pathlib import Path
from types import SimpleNamespace

_cli = argparse.ArgumentParser(description="Generate a right-index circle with Progressive Chunk Guidance.")
_cli.add_argument('--assets', type=Path, default=Path('.'), help='GestureLSM data/checkpoint directory')
_cli.add_argument('--audio', type=Path, default=Path('visualize/input/2_scott_0_1_1.wav'))
_cli.add_argument('--gt', type=Path, help='Paired SMPL-X NPZ; defaults to the audio sibling')
_cli.add_argument('--out', type=Path, default=Path('outputs/circle'))
_cli.add_argument('--checkpoint', type=Path, default=Path('ckpt/new_540_diffusion.bin'))
_cli_args = _cli.parse_args()
_assets = _cli_args.assets.resolve()
_my_args = SimpleNamespace(
    audio=str((_assets / _cli_args.audio).resolve()),
    gt=str((_assets / (_cli_args.gt or _cli_args.audio.with_suffix('.npz'))).resolve()),
    out=str(_cli_args.out.resolve()), mode='diffusion', control_json=None,
    control_joints='right_index', control_space='relative', control_density=-2,
    control_timing=None, circle_radius_multiplier=2.0, disable_auto_control=False,
    guidance_iters_early=0, guidance_iters_late=30, guidance_late_start=100,
    guidance_post_iters=40, guidance_scale_base=0.5, guidance_weight=1.0,
    guidance_active_norm='linear', guidance_chunk_delay=1, guidance_log_every=0,
    guidance_freeze_root=False, no_cache=False)
_config = Path(__file__).resolve().parent / 'configs/generation.yaml'
os.chdir(_assets)
sys.argv = [sys.argv[0], '-c', str(_config), '--test_ckpt', str((_assets / _cli_args.checkpoint).resolve())]
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import random
import hashlib

import shutil
import subprocess
import time
import warnings

import librosa
import lmdb
import numpy as np
import smplx
import torch
import torch.nn as nn
from loguru import logger
from transformers import pipeline

from dataloaders.build_vocab import Vocab  # noqa: F401  pickle needs it in __main__
from dataloaders.data_tools import joints_list
from models.vq.model import RVQVAE
from utils import config, other_tools, rotation_conversions as rc
import guidance as guidance_utils
# Imported for dynamic globals()[f'{part}_body_mask'] lookup below.
from utils.joints import hands_body_mask, lower_body_mask, upper_body_mask  # noqa: F401

warnings.simplefilter("ignore")

def set_random_seed(args):
    os.environ['PYTHONHASHSEED'] = str(args.random_seed)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.backends.cudnn.deterministic = args.deterministic #args.CUDNN_DETERMINISTIC
    torch.backends.cudnn.benchmark = args.benchmark
    torch.backends.cudnn.enabled = args.cudnn_enabled

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ===================================================================
# Trainer (audio-file variant of demo.BaseTrainer)
# ===================================================================
class HTMLTrainer:
    def __init__(self, args, cfg, audio_file, pose_file=None):
        # Stable per-audio tmp dir so MFA TextGrid + dataloader LMDB cache can be
        # reused across runs. Keyed on audio content + pose path so any input change
        # invalidates the cache automatically.
        with open(audio_file, "rb") as _af:
            _audio_hash = hashlib.md5(_af.read()).hexdigest()[:10]
        _pose_tag = hashlib.md5((pose_file or "").encode()).hexdigest()[:6]
        cache_tag = f"audio_{_audio_hash}_{_pose_tag}"
        self.tag = cache_tag
        tmp_dir = os.path.join(args.out_path, "custom", cache_tag)
        os.makedirs(tmp_dir, exist_ok=True)

        force_rebuild = getattr(_my_args, "no_cache", False)

        self.audio_path = os.path.join(tmp_dir, "tmp.wav")
        if force_rebuild or not os.path.exists(self.audio_path):
            shutil.copy(audio_file, self.audio_path)

        supplied_textgrid = Path(audio_file).with_suffix('.TextGrid')
        if supplied_textgrid.is_file():
            shutil.copy2(supplied_textgrid, Path(tmp_dir) / 'tmp.TextGrid')

        # Pose source for the dataloader (paired with the audio: used for seed +
        # length reference). Defaults to the .npz sibling of the audio file.
        if pose_file is None:
            pose_file = os.path.splitext(audio_file)[0] + ".npz"
        args.pose_file_path = os.path.abspath(pose_file)

        audio, ssr = librosa.load(self.audio_path, sr=args.audio_sr)

        # ASR → text → MFA → TextGrid. Skip if cached TextGrid already exists.
        lab_path = os.path.join(tmp_dir, "tmp.lab")
        self.textgrid_path = os.path.join(tmp_dir, "tmp.TextGrid")
        if force_rebuild and os.path.exists(self.textgrid_path):
            os.remove(self.textgrid_path)
        if os.path.exists(self.textgrid_path):
            logger.info(f"✓ cached TextGrid: {self.textgrid_path}")
        else:
            global ASR_PIPE
            if ASR_PIPE is None:
                ASR_PIPE = pipeline('automatic-speech-recognition',
                    model='openai/whisper-tiny.en', chunk_length_s=30, device=DEVICE)
            text = ASR_PIPE(audio, batch_size=8)["text"]
            with open(lab_path, "w", encoding="utf-8") as f:
                f.write(text)
            cmd = ["mfa", "align", tmp_dir, "english_us_arpa", "english_us_arpa", tmp_dir]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(
                    "MFA alignment failed; no TextGrid was generated.\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"stderr:\n{result.stderr.strip()}"
                )
            if not os.path.isfile(self.textgrid_path):
                raise RuntimeError(
                    "MFA reported success but did not generate the expected TextGrid: "
                    f"{self.textgrid_path}"
                )

        # Wipe a requested rebuild or a stale zero-entry LMDB. An interrupted
        # preprocessing run can leave an empty directory which build_cache()
        # otherwise treats as a valid cache forever.
        lmdb_dir = os.path.join(tmp_dir, "test", f"{args.pose_rep}_cache")
        if force_rebuild:
            if os.path.exists(lmdb_dir):
                shutil.rmtree(lmdb_dir)
        elif os.path.isdir(lmdb_dir):
            try:
                cache_env = lmdb.open(lmdb_dir, readonly=True, lock=False)
                with cache_env.begin() as txn:
                    cache_entries = txn.stat()["entries"]
                cache_env.close()
            except lmdb.Error as exc:
                logger.warning(f"Invalid dataloader cache ({exc}); rebuilding: {lmdb_dir}")
                cache_entries = 0
            if cache_entries == 0:
                logger.warning(f"Empty dataloader cache; rebuilding: {lmdb_dir}")
                shutil.rmtree(lmdb_dir)

        self.args = args
        self.cfg = cfg
        self.rank = 0
        args.textgrid_file_path = self.textgrid_path
        args.audio_file_path = self.audio_path
        args.tmp_dir = tmp_dir
        args.dataset = "beat_sep_single"

        # dataset / loader
        self.test_data = __import__(
            f"dataloaders.{args.dataset}", fromlist=["something"]
        ).CustomDataset(args, "test")
        self.test_loader = torch.utils.data.DataLoader(
            self.test_data, batch_size=1, shuffle=False,
            num_workers=args.loader_workers, drop_last=False,
        )

        # main model
        model_module = __import__(
            f"models.{cfg.model.model_name}", fromlist=["something"]
        )
        self.model = nn.DataParallel(
            getattr(model_module, cfg.model.g_name)(cfg), args.gpus
        ).cuda()

        # SMPLX
        self.smplx = smplx.create(
            args.data_path_1 + "smplx_models/",
            model_type="smplx", gender="NEUTRAL_2020",
            use_face_contour=False, num_betas=300,
            num_expression_coeffs=100, ext="npz", use_pca=False,
        ).to(self.rank).eval()

        # joint masks
        self.ori_joint_list = joints_list[args.ori_joints]
        self.joints = 55
        for part, key in [
            ("face", "beat_smplx_face"),
            ("upper", "beat_smplx_upper"),
            ("hands", "beat_smplx_hands"),
            ("lower", "beat_smplx_lower"),
        ]:
            mask = np.zeros(len(self.ori_joint_list) * 3)
            for jn in joints_list[key]:
                lo, hi = self.ori_joint_list[jn][1] - self.ori_joint_list[jn][0], self.ori_joint_list[jn][1]
                mask[lo:hi] = 1
            setattr(self, f"joint_mask_{part}", mask)

        # VQ-VAEs
        self.vq_model_upper = self._rvqvae(78, "upper")
        self.vq_model_hands = self._rvqvae(180, "hands")
        self.vq_model_lower = self._rvqvae(54 if not args.use_trans else 57, "lower")
        for m in (self.vq_model_upper,
                  self.vq_model_hands, self.vq_model_lower):
            m.eval().to(self.rank)
        self.vqvae_latent_scale = args.vqvae_latent_scale
        self.args.vae_length = 240

        # normalization
        self.use_trans = args.use_trans
        self.mean = np.load(args.mean_pose_path)
        self.std = np.load(args.std_pose_path)
        for part in ("upper", "hands", "lower"):
            mask = globals()[f"{part}_body_mask"]
            setattr(self, f"mean_{part}", torch.from_numpy(self.mean[mask]).cuda())
            setattr(self, f"std_{part}", torch.from_numpy(self.std[mask]).cuda())
        if self.use_trans:
            self.trans_mean = torch.from_numpy(np.load(args.mean_trans_path)).cuda()
            self.trans_std = torch.from_numpy(np.load(args.std_trans_path)).cuda()


    def _rvqvae(self, dim_pose, body_part):
        a = self.args
        model = RVQVAE(
            a, dim_pose, a.nb_code, a.code_dim, a.code_dim,
            a.down_t, a.stride_t, a.width, a.depth,
            a.dilation_growth_rate, a.vq_act, a.vq_norm,
        )
        model.load_state_dict(torch.load(getattr(a, f"vqvae_{body_part}_path"))["net"])
        return model

    @staticmethod
    def _inverse_selection(filtered_t, selection_array, n):
        selection_array = torch.from_numpy(selection_array).to(filtered_t.device)
        out = torch.zeros((n, 165), device=filtered_t.device, dtype=filtered_t.dtype)
        idx = torch.where(selection_array == 1)[0]
        for i in range(n):
            out[i, idx] = filtered_t[i]
        return out

    def _build_control_tensors(self, n_frames):
        entries = getattr(self, "control_entries", None) or []
        if not entries:
            return None
        device = self.mean_upper.device
        hint = torch.zeros((n_frames, self.joints, 3), device=device)
        mask = torch.zeros((n_frames, self.joints), device=device)
        for entry in entries:
            frame = int(entry["frame"])
            joint = int(entry["joint"])
            if frame < 0 or frame >= n_frames:
                logger.warning(
                    f"Skipping control outside generated range: frame={frame}"
                )
                continue
            if joint < 0 or joint >= self.joints:
                raise ValueError(
                    f"Control joint index out of range [0,{self.joints}): {joint}"
                )
            hint[frame, joint] = torch.tensor(
                entry["xyz"], device=device, dtype=hint.dtype
            )
            mask[frame, joint] = float(entry.get("weight", 1.0))
        if mask.sum() <= 0:
            return None
        return {"hint": hint, "mask": mask}

    def _lower_latents_to_trans(self, lower_latents):
        return guidance_utils.lower_latents_to_trans(
            lower_latents,
            self.vq_model_lower,
            self.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
        )

    @staticmethod
    def _to_control_space(joints, root_rot=None):
        if _my_args.control_space != "relative":
            return joints
        if root_rot is None:
            raise ValueError("--control_space relative requires root rotations")
        rel = joints - joints[..., 0:1, :]
        return torch.matmul(
            root_rot.transpose(-1, -2).unsqueeze(-3),
            rel.unsqueeze(-1),
        ).squeeze(-1)

    def _apply_index_virtual_tip(self, joints):
        info = getattr(self, "index_virtual_tip", None)
        if info is None:
            return joints

        spec = info["spec"]
        length = torch.as_tensor(
            info["length"],
            device=joints.device,
            dtype=joints.dtype,
        )
        virtual_tip = index_virtual_tip_torch(joints, spec, length)
        joints = joints.clone()
        joints[..., spec["tip"], :] = virtual_tip
        return joints

    def _latent_chunk_to_joints(self, latent, betas, freeze_root=True, trans_offset=None):
        return guidance_utils.latent_tensor_to_joints(
            latent,
            betas,
            self.smplx,
            self._inverse_selection,
            self.joint_mask_upper,
            self.joint_mask_lower,
            self.joint_mask_hands,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=self.args.pose_norm,
            use_trans=self.use_trans,
            freeze_root=freeze_root,
            trans_offset=trans_offset,
        )

    def _stitch_chunk_latents(self, chunk_latents):
        return guidance_utils.stitch_chunk_latents(chunk_latents, self.args.pre_frames)

    def _decode_full_latents(self, full_latents, freeze_root=False):
        return guidance_utils.decode_latents(
            full_latents,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=self.args.pose_norm,
            use_trans=self.use_trans,
            freeze_root=freeze_root,
        )

    def _full_latents_to_joints(self, full_latents, betas, freeze_root=True):
        return guidance_utils.latents_to_joints(
            full_latents,
            betas,
            self.smplx,
            self._inverse_selection,
            self.joint_mask_upper,
            self.joint_mask_lower,
            self.joint_mask_hands,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=self.args.pose_norm,
            use_trans=self.use_trans,
            freeze_root=freeze_root,
        )

    def _latent_batch_to_window_joints(self, latent, betas, freeze_root, round_l):
        decoded = guidance_utils.latent_batch_to_window_joints(
            latent,
            round_l,
            self.args.pose_length,
            self.args.pre_frames,
            betas,
            self.smplx,
            self._inverse_selection,
            self.joint_mask_upper,
            self.joint_mask_lower,
            self.joint_mask_hands,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=self.args.pose_norm,
            use_trans=self.use_trans,
            freeze_root=freeze_root,
            return_root_rot=(_my_args.control_space == "relative"),
        )
        if _my_args.control_space == "relative":
            joints, root_rot = decoded
        else:
            joints, root_rot = decoded, None
        joints = self._apply_index_virtual_tip(joints)
        return self._to_control_space(joints, root_rot)

    def _latent_delayed_window_joints(
            self,
            latent,
            betas,
            freeze_root,
            round_l,
            full_x0=None,
            chunk_indices=None):
        if full_x0 is None or chunk_indices is None:
            return self._latent_batch_to_window_joints(latent, betas, freeze_root, round_l)

        if torch.is_tensor(chunk_indices):
            indices = [int(i) for i in chunk_indices.detach().cpu().tolist()]
        else:
            indices = [int(i) for i in chunk_indices]

        full_context = full_x0.clone()
        full_context[indices] = latent
        all_windows = self._latent_batch_to_window_joints(
            full_context, betas, freeze_root, round_l
        )
        return all_windows[indices]

    def _update_dynamic_seeds(self, x0, first_seed):
        return guidance_utils.update_dynamic_seeds(x0, first_seed, self.args.pre_frames)

    def _load_data(self, dict_data):
        tar_pose_raw = dict_data["pose"]
        tar_pose = tar_pose_raw[:, :, :165].to(self.rank)
        tar_contact = tar_pose_raw[:, :, 165:169].to(self.rank)
        tar_trans = dict_data["trans"].to(self.rank)
        tar_trans_v = dict_data["trans_v"].to(self.rank)
        tar_exps = dict_data["facial"].to(self.rank)
        audio_key = "audio" if "audio" in dict_data else "audio_onset"
        in_audio = dict_data[audio_key].to(self.rank)
        in_word = dict_data["word"].to(self.rank)
        tar_beta = dict_data["beta"].to(self.rank)
        tar_id = dict_data["id"].to(self.rank).long()
        bs, n = tar_pose.shape[0], tar_pose.shape[1]

        tp_hands = tar_pose[:, :, 25 * 3:55 * 3]
        tp_hands = rc.axis_angle_to_matrix(tp_hands.reshape(bs, n, 30, 3))
        tp_hands = rc.matrix_to_rotation_6d(tp_hands).reshape(bs, n, 30 * 6)

        tp_upper = tar_pose[:, :, self.joint_mask_upper.astype(bool)]
        tp_upper = rc.axis_angle_to_matrix(tp_upper.reshape(bs, n, 13, 3))
        tp_upper = rc.matrix_to_rotation_6d(tp_upper).reshape(bs, n, 13 * 6)

        tp_leg = tar_pose[:, :, self.joint_mask_lower.astype(bool)]
        tp_leg = rc.axis_angle_to_matrix(tp_leg.reshape(bs, n, 9, 3))
        tp_leg = rc.matrix_to_rotation_6d(tp_leg).reshape(bs, n, 9 * 6)
        tp_lower = tp_leg

        if self.args.pose_norm:
            tp_upper = (tp_upper - self.mean_upper) / self.std_upper
            tp_hands = (tp_hands - self.mean_hands) / self.std_hands
            tp_lower = (tp_lower - self.mean_lower) / self.std_lower

        if self.use_trans:
            tar_trans_v = (tar_trans_v - self.trans_mean) / self.trans_std
            tp_lower = torch.cat([tp_lower, tar_trans_v], dim=-1)

        l_up = self.vq_model_upper.map2latent(tp_upper)
        l_hn = self.vq_model_hands.map2latent(tp_hands)
        l_lo = self.vq_model_lower.map2latent(tp_lower)
        latent_in = torch.cat([l_up, l_hn, l_lo], dim=2) / self.vqvae_latent_scale

        return {
            "in_audio": in_audio, "in_word": in_word,
            "tar_trans": tar_trans, "tar_exps": tar_exps, "tar_beta": tar_beta,
            "tar_pose": tar_pose, "latent_in": latent_in,
            "tar_id": tar_id, "tar_contact": tar_contact,
        }

    def _g_test(self, loaded_data):
        """Mirror of demo.BaseTrainer._g_test — produces rec_pose / rec_trans."""
        a = self.args
        bs, n = loaded_data["tar_pose"].shape[0], loaded_data["tar_pose"].shape[1]
        tar_pose = loaded_data["tar_pose"]
        tar_trans = loaded_data["tar_trans"]
        in_word = loaded_data["in_word"]
        in_audio = loaded_data["in_audio"]
        in_x0 = loaded_data["latent_in"]
        in_seed = loaded_data["latent_in"]

        remain = n % 8
        if remain:
            tar_pose = tar_pose[:, :-remain]
            tar_trans = tar_trans[:, :-remain]
            in_word = in_word[:, :-remain]
            in_x0 = in_x0[:, :in_x0.shape[1] - (remain // a.vqvae_squeeze_scale)]
            in_seed = in_seed[:, :in_x0.shape[1]]
            n -= remain

        vsq = a.vqvae_squeeze_scale
        roundt = (n - a.pre_frames * vsq) // (a.pose_length - a.pre_frames * vsq)
        round_l = a.pose_length - a.pre_frames * vsq
        control_full = self._build_control_tensors(n)
        betas = loaded_data["tar_beta"][:, 0]

        audio_chunks, word_chunks, id_chunks = [], [], []
        seed_chunks = []
        first_seed = in_seed[:, :a.pre_frames]
        model_forward_seconds = 0.0
        model_forward_calls = 0
        first_chunk_seconds = 0.0
        first_chunk_waves = 0
        first_chunk_diffusion_steps = 0
        first_chunk_post_steps = 0

        def timed_model_forward(cond):
            nonlocal model_forward_seconds, model_forward_calls
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            model_out = self.model(cond)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            model_forward_seconds += time.perf_counter() - start_time
            model_forward_calls += 1
            return model_out

        for i in range(roundt):
            audio_chunks.append(
                in_audio[:, i * (16000 // 30 * round_l):
                         (i + 1) * (16000 // 30 * round_l) + 16000 // 30 * a.pre_frames * vsq]
            )
            word_chunks.append(in_word[:, i * round_l:(i + 1) * round_l + a.pre_frames * vsq])
            id_chunks.append(loaded_data["tar_id"][:, i * round_l:(i + 1) * round_l + a.pre_frames])
            seed_chunks.append(torch.zeros_like(first_seed) if i > 0 else first_seed)

        final_chunks = None
        if control_full is not None and _my_args.mode == "diffusion":
            hint_chunks, mask_chunks = [], []
            for i in range(roundt):
                start = i * round_l
                end = start + a.pose_length
                chunk_hint = control_full["hint"][start:end].clone()
                chunk_mask = control_full["mask"][start:end].clone()
                if i > 0:
                    chunk_mask[:a.pre_frames * vsq] = 0
                hint_chunks.append(chunk_hint.unsqueeze(0))
                mask_chunks.append(chunk_mask.unsqueeze(0))

            hint_batch = torch.cat(hint_chunks, dim=0)
            mask_batch = torch.cat(mask_chunks, dim=0)
            if mask_batch.sum() > 0:
                cond = {"y": {
                    "audio_onset": torch.cat(audio_chunks, dim=0),
                    "word": torch.cat(word_chunks, dim=0),
                    "id": torch.cat(id_chunks, dim=0),
                    "seed": torch.cat(seed_chunks, dim=0),
                    "mask": (torch.zeros([roundt, 1, 1, a.pose_length], device=self.mean_upper.device) < 1),
                    "style_feature": torch.zeros([roundt, 512], device=self.mean_upper.device),
                    "control": {
                        "hint": hint_batch,
                        "mask": mask_batch,
                        "iters_early": _my_args.guidance_iters_early,
                        "iters_late": _my_args.guidance_iters_late,
                        "late_start": _my_args.guidance_late_start,
                        "post_iters": _my_args.guidance_post_iters,
                        "scale": _my_args.guidance_scale_base,
                        "weight": _my_args.guidance_weight,
                        "active_norm": _my_args.guidance_active_norm,
                        "chunk_delay": _my_args.guidance_chunk_delay,
                        "log_every": _my_args.guidance_log_every,
                        "freeze_root": _my_args.guidance_freeze_root,
                    },
                }}
                cond["y"]["guidance_fn"] = (
                    lambda x, freeze_root=True, betas=betas, round_l=round_l, **kwargs:
                    self._latent_delayed_window_joints(
                        x, betas, freeze_root, round_l, **kwargs
                    )
                )
                cond["y"]["seed_update_fn"] = (
                    lambda x, seed, first_seed=first_seed:
                    self._update_dynamic_seeds(x, first_seed)
                )
                logger.info(
                    "Dynamic-seed global guidance active: "
                    f"{roundt} chunks, {int((mask_batch > 0).sum().item())} keyframes, "
                    f"chunk_delay={_my_args.guidance_chunk_delay}"
                )
                model_out = timed_model_forward(cond)
                timing = model_out.get("timing", {})

                def timing_value(key, default=0.0):
                    value = timing.get(key, default)
                    if torch.is_tensor(value):
                        return value.detach().float().mean().item()
                    return value

                first_chunk_seconds = float(timing_value("first_chunk_seconds", 0.0))
                first_chunk_waves = int(timing_value("first_chunk_waves", 0))
                first_chunk_diffusion_steps = int(timing_value("first_chunk_diffusion_steps", 0))
                first_chunk_post_steps = int(timing_value("first_chunk_post_steps", 0))
                final_chunks = model_out["latents"].squeeze(2).permute(0, 2, 1)

        if final_chunks is None:
            rec_chunks = []
            last_sample = None
            for i in range(roundt):
                iseed = in_seed[:, i * round_l // vsq:(i + 1) * round_l // vsq + a.pre_frames]
                iseed = iseed[:, :a.pre_frames] if i == 0 else last_sample[:, -a.pre_frames:]
                cond = {"y": {
                    "audio_onset": audio_chunks[i],
                    "word": word_chunks[i],
                    "id": id_chunks[i],
                    "seed": iseed,
                    "mask": (torch.zeros([bs, 1, 1, a.pose_length], device=self.mean_upper.device) < 1),
                    "style_feature": torch.zeros([bs, 512], device=self.mean_upper.device),
                }}
                sample = timed_model_forward(cond)["latents"].squeeze(2).permute(0, 2, 1)
                last_sample = sample.clone()
                rec_chunks.append(sample)
            final_chunks = torch.cat(rec_chunks, dim=0)

        full_latents = self._stitch_chunk_latents(final_chunks)
        rec_upper, rec_hands, rec_lower, rec_trans = self._decode_full_latents(
            full_latents,
            freeze_root=False,
        )

        bs_l, n_l = rec_lower.shape[0], rec_lower.shape[1]
        ru = rc.matrix_to_axis_angle(
            rc.rotation_6d_to_matrix(rec_upper.reshape(bs_l, n_l, 13, 6))
        ).reshape(bs_l * n_l, 13 * 3)
        rh = rc.matrix_to_axis_angle(
            rc.rotation_6d_to_matrix(rec_hands.reshape(bs_l, n_l, 30, 6))
        ).reshape(bs_l * n_l, 30 * 3)
        rl = rc.matrix_to_axis_angle(
            rc.rotation_6d_to_matrix(rec_lower[..., :54].reshape(bs_l, n_l, 9, 6))
        ).reshape(bs_l * n_l, 9 * 3)

        N = bs_l * n_l
        rec_pose = (self._inverse_selection(ru, self.joint_mask_upper, N)
                    + self._inverse_selection(rl, self.joint_mask_lower, N)
                    + self._inverse_selection(rh, self.joint_mask_hands, N))
        rec_pose[:, 66:69] = tar_pose.reshape(bs * n, 55 * 3)[:N, 66:69]

        n = n - ((n - a.pre_frames * vsq) % (a.pose_length - a.pre_frames * vsq))
        return {
            "rec_pose_aa": rec_pose.reshape(bs_l, n_l, 165),
            "rec_trans": rec_trans,
            "tar_beta": loaded_data["tar_beta"][:, :n_l],
            "model_forward_seconds": model_forward_seconds,
            "model_forward_calls": model_forward_calls,
            "first_chunk_seconds": first_chunk_seconds,
            "first_chunk_waves": first_chunk_waves,
            "first_chunk_diffusion_steps": first_chunk_diffusion_steps,
            "first_chunk_post_steps": first_chunk_post_steps,
        }

    @torch.no_grad()
    def run_inference(self):
        self.model.eval()
        self.smplx.eval()
        for batch in self.test_loader:
            loaded = self._load_data(batch)
            return self._g_test(loaded)
        raise RuntimeError("test loader produced no batches")


# ===================================================================
# SMPLX → joint positions
# ===================================================================
@torch.no_grad()
def smplx_to_joints(smplx_model, rec_pose_aa, rec_trans, betas):
    """rec_pose_aa: [N, 165], rec_trans: [N, 3], betas: [300] → joints [N, 55, 3]."""
    N = rec_pose_aa.shape[0]
    aa = rec_pose_aa.reshape(N, 55, 3)
    body_betas = betas.unsqueeze(0).expand(N, -1).to(rec_pose_aa.device).float()
    out = smplx_model(
        betas=body_betas,
        global_orient=aa[:, 0],
        body_pose=aa[:, 1:22].reshape(N, 63),
        jaw_pose=aa[:, 22],
        leye_pose=aa[:, 23],
        reye_pose=aa[:, 24],
        left_hand_pose=aa[:, 25:40].reshape(N, 45),
        right_hand_pose=aa[:, 40:55].reshape(N, 45),
        transl=rec_trans.float(),
        expression=torch.zeros(N, 100, device=rec_pose_aa.device),
        return_verts=False,
    )
    return out.joints[:, :55].detach().cpu().numpy()  # [N, 55, 3]


# ===================================================================
# Main
# ===================================================================
ASR_PIPE = None  # lazily initialised in main


def expected_generated_frames(n_frames, args):
    remain = n_frames % 8
    if remain:
        n_frames -= remain
    seed_frames = args.pre_frames * args.vqvae_squeeze_scale
    round_l = args.pose_length - seed_frames
    if n_frames < args.pose_length:
        return 0
    return n_frames - ((n_frames - seed_frames) % round_l)


CONTROL_JOINT_GROUPS = {
    "head": (15,),
    "left_wrist": (20,),
    "right_wrist": (21,),
    "all": (15, 20, 21),
    "pelvis": (0,),
    "left_index": (27,),
    "right_index": (42,),
}
CIRCLE_CONTROL_PERIOD_SECONDS = 2.0
CIRCLE_CONTROL_START_FRAME = 300
CIRCLE_CONTROL_END_FRAME = 400
CIRCLE_CONTROL_RADIUS_SCALE = 2.0
CIRCLE_CONTROL_HEIGHT_OFFSET = 0.10
CIRCLE_WINDOW_CENTER_FRAME = 323
CIRCLE_WINDOW_CONTROL_FRAMES = 20
CIRCLE_WINDOW_FORWARD_OFFSET = 0.25


INDEX_STRAIGHTEN_JOINTS = {
    "left_index": {
        "joints": (25, 26, 27),
        "wrist": 20,
        "base": 25,
        "tip": 27,
        "mean_attr": "left_hand_mean",
        "offset": 25,
    },
    "right_index": {
        "joints": (40, 41, 42),
        "wrist": 21,
        "base": 40,
        "tip": 42,
        "mean_attr": "right_hand_mean",
        "offset": 40,
    },
}


def straighten_control_index_pose(rec_pose_aa, control_joints, smplx_model):
    spec = INDEX_STRAIGHTEN_JOINTS.get(control_joints)
    if spec is None:
        return rec_pose_aa

    pose = rec_pose_aa.reshape(-1, 55, 3).clone()
    hand_mean = getattr(smplx_model, spec["mean_attr"], None)
    if hand_mean is None:
        logger.warning(f"SMPL-X model has no {spec['mean_attr']}; using zero index pose")
        hand_mean = torch.zeros(45, device=pose.device, dtype=pose.dtype)
    hand_mean = hand_mean.to(device=pose.device, dtype=pose.dtype).reshape(15, 3)
    for joint in spec["joints"]:
        pose[:, joint] = -hand_mean[joint - spec["offset"]]
    logger.info(
        f"Postprocessed {control_joints}: canceled SMPL-X hand mean for joints {list(spec['joints'])}"
    )
    return pose.reshape_as(rec_pose_aa)


def calibrate_index_virtual_length(gt_joints_straight, control_joints):
    spec = INDEX_STRAIGHTEN_JOINTS.get(control_joints)
    if spec is None:
        return None

    length = np.linalg.norm(
        gt_joints_straight[:, spec["tip"]] - gt_joints_straight[:, spec["base"]],
        axis=-1,
    )
    length = float(np.median(length[np.isfinite(length)]))
    length = max(length, 1e-4)
    logger.info(
        f"Calibrated {control_joints} virtual straight-tip length: {length:.4f}m "
        f"(Function A, no optimization)"
    )
    return length


def index_virtual_tip_np(joints, control_joints, length):
    spec = INDEX_STRAIGHTEN_JOINTS[control_joints]
    wrist = joints[..., spec["wrist"], :]
    base = joints[..., spec["base"], :]
    direction = base - wrist
    norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    direction = direction / np.maximum(norm, 1e-6)
    return base + direction * length


def index_virtual_tip_torch(joints, spec, length):
    wrist = joints[..., spec["wrist"], :]
    base = joints[..., spec["base"], :]
    direction = base - wrist
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
    return base + direction * length


def root_relative_np(points, pelvis, root_rot):
    return np.einsum("...ji,...j->...i", root_rot, points - pelvis)


def root_local_to_world_np(points, pelvis, root_rot):
    return np.einsum("...ij,...j->...i", root_rot, points) + pelvis


def control_entry_joint_position(entry, joints_frame, control_joints, index_virtual_length):
    joint = int(entry["joint"])
    spec = INDEX_STRAIGHTEN_JOINTS.get(control_joints)
    if (
        spec is not None
        and index_virtual_length is not None
        and joint == int(spec["tip"])
    ):
        return index_virtual_tip_np(joints_frame, control_joints, index_virtual_length)
    return joints_frame[joint]


def _circle_radius_for_joint(joint, median_distance):
    if joint == 15:
        return float(np.clip(median_distance * 0.10, 0.04, 0.06))
    return float(np.clip(median_distance * 0.33, 0.08, 0.12))


def build_circle_control_entries(gt_joints, gt_root_rot, max_frame, args, control_joints, control_space, only_frame=None, only_frames=None, forward_offset=0.0):
    joints = CONTROL_JOINT_GROUPS[control_joints]
    if 0 in joints and control_space == "relative":
        raise ValueError("--control_density -2 cannot control pelvis in relative space")

    last_frame = min(max_frame, gt_joints.shape[0]) - 1
    if last_frame < 0:
        return []
    start_frame = max(0, CIRCLE_CONTROL_START_FRAME)
    end_frame = min(last_frame, CIRCLE_CONTROL_END_FRAME)
    if end_frame < start_frame:
        raise ValueError(
            f"Circle control frame range is empty: start={start_frame}, end={end_frame}, last={last_frame}"
        )

    if only_frames is not None:
        frames = [int(frame) for frame in only_frames]
        bad_frames = [frame for frame in frames if frame < start_frame or frame > end_frame]
        if bad_frames:
            raise ValueError(
                f"Circle control frames {bad_frames} are outside "
                f"circle range {start_frame}-{end_frame}"
            )
    elif only_frame is not None:
        only_frame = int(only_frame)
        if only_frame < start_frame or only_frame > end_frame:
            raise ValueError(
                f"Single circle control frame {only_frame} is outside "
                f"circle range {start_frame}-{end_frame}"
            )
        frames = [only_frame]
    else:
        frames = list(range(start_frame, end_frame + 1))
    pelvis = gt_joints[: last_frame + 1, 0]
    root_local_joints = root_relative_np(
        gt_joints[: last_frame + 1],
        pelvis[:, None, :],
        gt_root_rot[: last_frame + 1, None, :, :],
    )
    fps = float(getattr(args, "pose_fps", 30) or 30)
    period_frames = max(1, int(round(CIRCLE_CONTROL_PERIOD_SECONDS * fps)))
    entries = []
    for joint in joints:
        rel = root_local_joints[:, joint]
        median_rel = np.median(rel, axis=0)
        median_distance = float(np.median(np.linalg.norm(rel, axis=1)))
        base_radius = _circle_radius_for_joint(joint, median_distance) * CIRCLE_CONTROL_RADIUS_SCALE
        radius_multiplier = max(0.01, float(_my_args.circle_radius_multiplier))
        radius = base_radius * radius_multiplier
        front_distance = max(0.28, min(0.45, median_distance * 0.75))
        relative_center_base = np.array([
            0.0,
            median_rel[1] + CIRCLE_CONTROL_HEIGHT_OFFSET,
            front_distance,
        ], dtype=np.float32)
        if control_space == "absolute":
            center = root_local_to_world_np(
                relative_center_base,
                pelvis[start_frame],
                gt_root_rot[start_frame],
            ).astype(np.float32)
            center[1] += radius - base_radius
        else:
            center = relative_center_base.copy()
            center[1] += radius - base_radius
            center[2] += float(forward_offset)
        speed = 2 * np.pi * radius / CIRCLE_CONTROL_PERIOD_SECONDS
        logger.info(
            f"Circle control joint={joint}: frames={frames[0]}-{frames[-1]} "
            f"space={control_space} center={center.round(3).tolist()} radius={radius:.3f}m "
            f"forward_offset={float(forward_offset):.3f}m "
            f"radius_multiplier={radius_multiplier:.2f} period={CIRCLE_CONTROL_PERIOD_SECONDS:.2f}s "
            f"speed={speed:.3f}m/s"
        )
        for frame in frames:
            theta = 2 * np.pi * (frame - start_frame) / period_frames
            xyz = center.copy()
            xyz[0] = center[0] + radius * np.cos(theta)
            xyz[1] = center[1] + radius * np.sin(theta)
            entry = {
                "frame": int(frame),
                "joint": int(joint),
                "xyz": xyz.tolist(),
                "space": control_space,
                "circle": True,
            }
            if control_space == "absolute":
                entry["xyz_abs"] = xyz.tolist()
            entries.append(entry)
    return entries


def _control_entry_display_point(entry, gen_joints, gen_root_rot):
    control_space = entry.get("space", _my_args.control_space)
    if control_space == "relative":
        frame = int(entry["frame"])
        target_offset = np.asarray(entry.get("final_xyz", entry["xyz"]), dtype=np.float32)
        return root_local_to_world_np(target_offset, gen_joints[frame, 0], gen_root_rot[frame])
    return np.asarray(
        entry.get("final_xyz_abs", entry.get("final_xyz", entry.get("xyz_abs", entry["xyz"]))),
        dtype=np.float32,
    )


def main():
    global ASR_PIPE
    args, cfg = config.parse_args()
    set_random_seed(args)
    control_entries = []
    if control_entries and cfg.model.g_name != "GestureDiffusion":
        raise ValueError("--control_json requires --mode diffusion or a GestureDiffusion config")
    if _my_args.control_space == "relative" and any(
        int(entry["joint"]) == 0 for entry in control_entries
    ):
        raise ValueError("--control_space relative cannot control pelvis: pelvis-to-pelvis offset is always zero")

    out_dir = os.path.abspath(_my_args.out)
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"Output dir: {out_dir}")


    # Resolve GT npz path once: used both by the dataloader (as pose source) and
    # by the per-frame GT joint comparison below.
    gt_path = _my_args.gt or os.path.splitext(_my_args.audio)[0] + ".npz"
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT npz not found: {gt_path}")

    trainer = HTMLTrainer(args, cfg, audio_file=_my_args.audio, pose_file=gt_path)
    other_tools.load_checkpoints(trainer.model, args.test_ckpt, args.g_name)

    # ---- Ground truth ----
    gt = np.load(gt_path, allow_pickle=True)
    gt_pose_aa = torch.from_numpy(gt["poses"]).float().to(DEVICE)
    gt_trans = torch.from_numpy(gt["trans"]).float().to(DEVICE)
    gt_betas = torch.from_numpy(gt["betas"]).float().to(DEVICE)
    gt_joints = smplx_to_joints(trainer.smplx, gt_pose_aa, gt_trans, gt_betas)
    gt_root_rot = (
        rc.axis_angle_to_matrix(gt_pose_aa.reshape(-1, 55, 3)[:, 0])
        .detach()
        .cpu()
        .numpy()
    )
    gt_pose_straight_aa = straighten_control_index_pose(
        gt_pose_aa.reshape(-1, 165),
        _my_args.control_joints,
        trainer.smplx,
    )
    gt_joints_straight = smplx_to_joints(
        trainer.smplx,
        gt_pose_straight_aa,
        gt_trans,
        gt_betas,
    )
    index_virtual_length = calibrate_index_virtual_length(
        gt_joints_straight,
        _my_args.control_joints,
    )
    trainer.index_virtual_tip = None
    if index_virtual_length is not None:
        trainer.index_virtual_tip = {
            "spec": INDEX_STRAIGHTEN_JOINTS[_my_args.control_joints],
            "length": index_virtual_length,
        }

    if _my_args.control_space == "relative" and _my_args.control_joints == "pelvis":
        raise ValueError("--control_space relative cannot control pelvis: pelvis-to-pelvis offset is always zero")

    generated_len = expected_generated_frames(gt_joints.shape[0], args)
    control_entries = build_circle_control_entries(
        gt_joints, gt_root_rot, generated_len, args,
        _my_args.control_joints, _my_args.control_space)
    trainer.control_entries = control_entries if _my_args.mode == "diffusion" else []

    # ---- Generation ----
    out = trainer.run_inference()
    model_forward_seconds = float(out.get("model_forward_seconds", 0.0))
    model_forward_calls = int(out.get("model_forward_calls", 0))
    generated_frames = int(out["rec_pose_aa"].shape[1])
    generated_seconds = generated_frames / float(args.pose_fps)
    if model_forward_calls > 0:
        logger.info(
            "Model-only speed: "
            f"{model_forward_seconds:.3f}s over {model_forward_calls} forward call(s), "
            f"motion={generated_seconds:.3f}s, "
            f"rtf={model_forward_seconds / max(generated_seconds, 1e-9):.3f}"
        )
    first_chunk_seconds = float(out.get("first_chunk_seconds", 0.0))
    if first_chunk_seconds > 0.0:
        first_chunk_waves = int(out.get("first_chunk_waves", 0))
        first_chunk_motion_seconds = float(args.pose_length) / float(args.pose_fps)
        logger.info(
            "First-chunk model speed: "
            f"{first_chunk_seconds:.3f}s over {first_chunk_waves} wave(s), "
            f"diffusion_steps={int(out.get('first_chunk_diffusion_steps', 0))}, "
            f"post_steps={int(out.get('first_chunk_post_steps', 0))}, "
            f"chunk_motion={first_chunk_motion_seconds:.3f}s, "
            f"rtf={first_chunk_seconds / max(first_chunk_motion_seconds, 1e-9):.3f}"
        )
    rec_pose_aa = out["rec_pose_aa"].reshape(-1, 165)
    rec_pose_aa = straighten_control_index_pose(rec_pose_aa, _my_args.control_joints, trainer.smplx)
    rec_trans = out["rec_trans"].reshape(-1, 3)
    betas = out["tar_beta"][0, 0]
    gen_joints = smplx_to_joints(trainer.smplx, rec_pose_aa, rec_trans, betas)
    gen_root_rot = (
        rc.axis_angle_to_matrix(rec_pose_aa.reshape(-1, 55, 3)[:, 0])
        .detach()
        .cpu()
        .numpy()
    )

    fps = int(args.pose_fps)
    control_error_values = []
    circle_log_stride = max(1, fps)
    for entry in control_entries:
        frame = int(entry["frame"])
        joint = int(entry["joint"])
        if 0 <= frame < gen_joints.shape[0] and 0 <= joint < gen_joints.shape[1]:
            target = np.asarray(entry.get("final_xyz", entry["xyz"]), dtype=np.float32)
            control_space = entry.get("space", _my_args.control_space)
            gen_joint = control_entry_joint_position(
                entry,
                gen_joints[frame],
                _my_args.control_joints,
                index_virtual_length,
            )
            if control_space == "relative":
                gen_value = root_relative_np(gen_joint, gen_joints[frame, 0], gen_root_rot[frame])
            else:
                gen_value = gen_joint
            err = np.linalg.norm(gen_value - target)
            control_error_values.append(err)
            if not entry.get("circle") or frame % circle_log_stride == 0:
                logger.info(
                    f"Final {control_space} control error frame={frame} joint={joint}: {err:.6f} "
                    f"gen={gen_value.tolist()} target={target.tolist()}"
                )
    if control_error_values:
        control_error_values = np.asarray(control_error_values, dtype=np.float32)
        logger.info(
            "Final control error summary: "
            f"mean={control_error_values.mean():.6f} "
            f"p90={np.percentile(control_error_values, 90):.6f} "
            f"max={control_error_values.max():.6f}"
        )


    # ---- Write canonical generation (rotations + translation + betas) ----
    np.savez(
        os.path.join(out_dir, "gen_rotation.npz"),
        poses=rec_pose_aa.detach().cpu().numpy(),
        trans=rec_trans.detach().cpu().numpy(),
        betas=betas.detach().cpu().numpy(),
        fps=np.int32(fps),
    )

    # ---- Write viewer-only joint positions ----
    np.savez(
        os.path.join(out_dir, "gen_position.npz"),
        joints=gen_joints,
        fps=np.int32(fps),
    )
    np.savez(
        os.path.join(out_dir, "gt_position.npz"),
        joints=gt_joints,
        fps=np.int32(fps),
    )
    valid_controls = [
        entry for entry in control_entries
        if 0 <= int(entry["frame"]) < gen_joints.shape[0]
        and 0 <= int(entry["joint"]) < gen_joints.shape[1]
    ]
    if valid_controls:
        np.savez(
            os.path.join(out_dir, "control_position.npz"),
            frames=np.array([int(entry["frame"]) for entry in valid_controls], dtype=np.int32),
            joints=np.array([int(entry["joint"]) for entry in valid_controls], dtype=np.int32),
            points=np.array([
                _control_entry_display_point(entry, gen_joints, gen_root_rot)
                for entry in valid_controls
            ], dtype=np.float32),
            fps=np.int32(fps),
        )

    # ---- Copy audio ----
    shutil.copy(_my_args.audio, os.path.join(out_dir, "speech.wav"))

    logger.info(
        f"Wrote {out_dir} "
        f"(gen {gen_joints.shape[0]} fr | gt {gt_joints.shape[0]} fr @ {fps} fps)"
    )


if __name__ == "__main__":
    import sys
    main()
    sys.stdout.flush()
    sys.stderr.flush()
