"""Inference-only GestureLSM runtime for spatial control."""
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Dict
import numpy as np
import smplx
import torch
from loguru import logger
from models.vq.model import RVQVAE
from utils import other_tools, rotation_conversions as rc
from utils.joints import hands_body_mask, lower_body_mask, upper_body_mask
from dataloaders.data_tools import joints_list
import guidance as guidance_utils


def _control_cfg_value(cfg, name, default):
    return cfg.control_eval.get(name, default)


class Runtime:
    def __init__(self, cfg, checkpoint):
        self.cfg = cfg
        self.args = SimpleNamespace(num_quantizers=6, shared_codebook=False,
            quantize_dropout_prob=0.2, quantize_dropout_cutoff_index=0, mu=0.99, beta=1.0)
        self.rank = 0
        self.joints = 55
        self.smplx = smplx.create(
            str(Path(cfg.data.data_path_1) / 'smplx_models'), model_type='smplx',
            gender='NEUTRAL_2020', use_face_contour=False, num_betas=300,
            num_expression_coeffs=100, ext='npz', use_pca=False).cuda().eval()
        self.ori_joint_list = joints_list['beat_smplx_joints']
        for part in ('face', 'upper', 'hands', 'lower'):
            mask = np.zeros(len(self.ori_joint_list) * 3)
            for joint in joints_list['beat_smplx_' + part]:
                width, end = self.ori_joint_list[joint]
                mask[end-width:end] = 1
            setattr(self, 'joint_mask_' + part, mask)
        self.model = torch.nn.DataParallel(
            importlib.import_module('models.Diffusion').GestureDiffusion(cfg), [0]).cuda().eval()
        other_tools.load_checkpoints(self.model, str(checkpoint), 'GestureDiffusion')
        self.vq_models = self._create_body_vq_models()
        self.vq_model_upper, self.vq_model_hands, self.vq_model_lower = self.vq_models.values()
        for model in self.vq_models.values():
            model.cuda().eval().requires_grad_(False)
        self.model.requires_grad_(False)
        self.smplx.requires_grad_(False)
        self.mean = np.load('./mean_std/beatx_2_330_mean.npy')
        self.std = np.load('./mean_std/beatx_2_330_std.npy')
        for part in ('upper','hands','lower'):
            mask = globals()[part + '_body_mask']
            setattr(self, 'mean_' + part, torch.from_numpy(self.mean[mask]).cuda())
            setattr(self, 'std_' + part, torch.from_numpy(self.std[mask]).cuda())
        self.trans_mean = torch.from_numpy(np.load('./mean_std/beatx_2_trans_mean.npy')).cuda()
        self.trans_std = torch.from_numpy(np.load('./mean_std/beatx_2_trans_std.npy')).cuda()


    def _create_body_vq_models(self) -> Dict[str, RVQVAE]:
        """Create VQ-VAE models for body parts."""
        vq_configs = {
            "upper": {"dim_pose": 78},
            "hands": {"dim_pose": 180},
            "lower": {"dim_pose": 57},
        }

        vq_models = {}
        for part, config in vq_configs.items():
            model = self._create_rvqvae_model(config["dim_pose"], part)
            vq_models[part] = model

        return vq_models


    def _create_rvqvae_model(self, dim_pose: int, body_part: str) -> RVQVAE:
        """Create a single RVQVAE model with specified configuration."""

        vq_args = self.args
        vq_args.num_quantizers = 6
        vq_args.shared_codebook = False
        vq_args.quantize_dropout_prob = 0.2
        vq_args.quantize_dropout_cutoff_index = 0
        vq_args.mu = 0.99
        vq_args.beta = 1.0
        model = RVQVAE(
            vq_args,
            input_width=dim_pose,
            nb_code=1024,
            code_dim=128,
            output_emb_width=128,
            down_t=2,
            stride_t=2,
            width=512,
            depth=3,
            dilation_growth_rate=3,
            activation="relu",
            norm=None,
        )

        # Load pretrained weights
        checkpoint_path = getattr(self.cfg, f"vqvae_{body_part}_path")
        model.load_state_dict(torch.load(checkpoint_path)["net"])
        return model


    def inverse_selection(self, filtered_t, selection_array, n):
        original_shape_t = np.zeros((n, selection_array.size))
        selected_indices = np.where(selection_array == 1)[0]
        for i in range(n):
            original_shape_t[i, selected_indices] = filtered_t[i]
        return original_shape_t


    def inverse_selection_tensor(self, filtered_t, selection_array, n):
        selection_array = torch.from_numpy(selection_array).cuda()
        original_shape_t = torch.zeros((n, 165)).cuda()
        selected_indices = torch.where(selection_array == 1)[0]
        for i in range(n):
            original_shape_t[i, selected_indices] = filtered_t[i]
        return original_shape_t


    def _load_data(self, dict_data):
        facial_rep = dict_data["facial"].to(self.rank)
        beta = dict_data["beta"].to(self.rank)
        tar_trans = dict_data["trans"].to(self.rank)
        tar_id = dict_data["id"].to(self.rank)

        # process the pose data
        tar_pose = dict_data["pose"][:, :, :165].to(self.rank)
        tar_trans_v = dict_data["trans_v"].to(self.rank)
        tar_trans = dict_data["trans"].to(self.rank)
        bs, n, j = tar_pose.shape[0], tar_pose.shape[1], self.joints
        tar_pose_hands = tar_pose[:, :, 25 * 3 : 55 * 3]
        tar_pose_hands = rc.axis_angle_to_matrix(tar_pose_hands.reshape(bs, n, 30, 3))
        tar_pose_hands = rc.matrix_to_rotation_6d(tar_pose_hands).reshape(bs, n, 30 * 6)

        tar_pose_upper = tar_pose[:, :, self.joint_mask_upper.astype(bool)]
        tar_pose_upper = rc.axis_angle_to_matrix(tar_pose_upper.reshape(bs, n, 13, 3))
        tar_pose_upper = rc.matrix_to_rotation_6d(tar_pose_upper).reshape(bs, n, 13 * 6)

        tar_pose_leg = tar_pose[:, :, self.joint_mask_lower.astype(bool)]
        tar_pose_leg = rc.axis_angle_to_matrix(tar_pose_leg.reshape(bs, n, 9, 3))
        tar_pose_leg = rc.matrix_to_rotation_6d(tar_pose_leg).reshape(bs, n, 9 * 6)

        tar_pose_lower = tar_pose_leg

        tar_pose_upper = (tar_pose_upper - self.mean_upper) / self.std_upper
        tar_pose_hands = (tar_pose_hands - self.mean_hands) / self.std_hands
        tar_pose_lower = (tar_pose_lower - self.mean_lower) / self.std_lower

        tar_trans_v = (tar_trans_v - self.trans_mean) / self.trans_std
        tar_pose_lower = torch.cat([tar_pose_lower, tar_trans_v], dim=-1)

        latent_upper_top = self.vq_model_upper.map2latent(tar_pose_upper)
        latent_hands_top = self.vq_model_hands.map2latent(tar_pose_hands)
        latent_lower_top = self.vq_model_lower.map2latent(tar_pose_lower)


        # latent_in = torch.cat([latent_upper_top, latent_hands_top, latent_lower_top], dim=2)
        latent_in = (
            torch.cat([latent_upper_top, latent_hands_top, latent_lower_top], dim=2) / 5
        )

        word = dict_data.get("word", None)
        if word is not None:
            word = word.to(self.rank)

        # style feature is always None (without annotation, we never know what it is)
        style_feature = None

        audio_onset = None
        if self.cfg.data.onset_rep:
            audio_onset = dict_data["audio_onset"].to(self.rank)

        return {
            "audio_onset": audio_onset,
            "word": word,
            "latent_in": latent_in,
            "tar_id": tar_id,
            "facial_rep": facial_rep,
            "beta": beta,
            "tar_pose": tar_pose,
            "trans": tar_trans,
            "style_feature": style_feature,
        }


    def _control_eval_threshold_m(self):
        return float(_control_cfg_value(self.cfg, "threshold_m", 0.05))


    def _axis_angle_to_smplx_joints(self, pose_aa, trans, beta, exps=None):
        bs, n = pose_aa.shape[:2]
        pose_flat = pose_aa.reshape(bs * n, self.joints * 3)
        beta_flat = beta.reshape(bs * n, -1)
        trans_flat = trans.reshape(bs * n, 3)
        if exps is None:
            exps_flat = torch.zeros(bs * n, 100, device=pose_aa.device, dtype=pose_aa.dtype)
        else:
            exps_flat = exps.reshape(bs * n, 100)
        out = self.smplx(
            betas=beta_flat,
            transl=trans_flat,
            expression=exps_flat,
            jaw_pose=pose_flat[:, 66:69],
            global_orient=pose_flat[:, :3],
            body_pose=pose_flat[:, 3 : 21 * 3 + 3],
            left_hand_pose=pose_flat[:, 25 * 3 : 40 * 3],
            right_hand_pose=pose_flat[:, 40 * 3 : 55 * 3],
            return_joints=True,
            leye_pose=pose_flat[:, 69:72],
            reye_pose=pose_flat[:, 72:75],
        )
        return out["joints"].reshape(bs, n, 127, 3)


    def _lower_latents_to_trans(self, lower_latents):
        return guidance_utils.lower_latents_to_trans(
            lower_latents,
            self.vq_model_lower,
            self.cfg.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
        )


    def _latent_chunk_to_joints(self, latent, betas, freeze_root=True, trans_offset=None):
        return guidance_utils.latent_tensor_to_joints(
            latent,
            betas,
            self.smplx,
            self.inverse_selection_tensor,
            self.joint_mask_upper,
            self.joint_mask_lower,
            self.joint_mask_hands,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.cfg.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=getattr(self.cfg.data, "pose_norm", True),
            use_trans=True,
            freeze_root=freeze_root,
            trans_offset=trans_offset,
        )


    @staticmethod
    def _to_control_space(joints, space, root_rot=None):
        if space != "relative":
            return joints
        if root_rot is None:
            raise ValueError("control space 'relative' requires root rotations")
        rel = joints - joints[..., 0:1, :]
        if torch.is_tensor(rel):
            return torch.matmul(
                root_rot.transpose(-1, -2).unsqueeze(-3),
                rel.unsqueeze(-1),
            ).squeeze(-1)
        return np.einsum("...ji,...kj->...ki", root_rot, rel)


    def _latent_batch_to_window_joints(self, latent, betas, freeze_root, round_l, control_space="absolute"):
        decoded = guidance_utils.latent_batch_to_window_joints(
            latent,
            round_l,
            self.cfg.data.pose_length,
            self.cfg.pre_frames,
            betas,
            self.smplx,
            self.inverse_selection_tensor,
            self.joint_mask_upper,
            self.joint_mask_lower,
            self.joint_mask_hands,
            self.vq_model_upper,
            self.vq_model_hands,
            self.vq_model_lower,
            self.cfg.vqvae_latent_scale,
            self.trans_mean,
            self.trans_std,
            self.mean_upper,
            self.std_upper,
            self.mean_hands,
            self.std_hands,
            self.mean_lower,
            self.std_lower,
            pose_norm=getattr(self.cfg.data, "pose_norm", True),
            use_trans=True,
            freeze_root=freeze_root,
            return_root_rot=(control_space == "relative"),
        )
        if control_space == "relative":
            joints, root_rot = decoded
        else:
            joints, root_rot = decoded, None
        return self._to_control_space(joints, control_space, root_rot)


    def _latent_delayed_window_joints(
            self,
            latent,
            betas,
            freeze_root,
            round_l,
            control_space="absolute",
            full_x0=None,
            chunk_indices=None):
        if full_x0 is None or chunk_indices is None:
            return self._latent_batch_to_window_joints(
                latent, betas, freeze_root, round_l, control_space
            )

        if torch.is_tensor(chunk_indices):
            indices = [int(i) for i in chunk_indices.detach().cpu().tolist()]
        else:
            indices = [int(i) for i in chunk_indices]

        full_context = full_x0.clone()
        full_context[indices] = latent
        all_windows = self._latent_batch_to_window_joints(
            full_context, betas, freeze_root, round_l, control_space
        )
        return all_windows[indices]


    def _update_dynamic_seeds(self, x0, first_seed):
        return guidance_utils.update_dynamic_seeds(x0, first_seed, self.cfg.pre_frames)


    def _build_control_from_target(self, target_joints, setting, rng, root_rot=None):
        control_space = setting.get("space", "absolute")
        target_joints = self._to_control_space(
            target_joints[:, :, :55],
            control_space,
            root_rot,
        )
        bs, n = target_joints.shape[:2]
        hint = torch.zeros_like(target_joints)
        mask = torch.zeros(bs, n, 55, device=target_joints.device, dtype=target_joints.dtype)
        density = int(setting["density"])
        seed_frames = self.cfg.pre_frames * self.cfg.vqvae_squeeze_scale
        round_l = self.cfg.data.pose_length - seed_frames
        if density == -1:
            frames = list(range(self.cfg.data.pose_length - 1, n, round_l))
            if not frames or frames[-1] != n - 1:
                frames.append(n - 1)
            frames_by_batch = [np.asarray(frames, dtype=np.int64) for _ in range(bs)]
        else:
            frames_by_batch = []
            for b in range(bs):
                selected = []
                for start in range(0, n, round_l):
                    chunk_start = start if start == 0 else start + seed_frames
                    chunk_end = min(start + self.cfg.data.pose_length, n)
                    if chunk_start >= chunk_end:
                        continue
                    eligible = np.arange(chunk_start, chunk_end, dtype=np.int64)
                    if density in (1, 2, 5):
                        frame_count = min(len(eligible), density)
                    else:
                        frame_count = min(len(eligible), int(len(eligible) * density / 100))
                    if frame_count > 0:
                        selected.extend(rng.choice(eligible, frame_count, replace=False).tolist())
                if not selected:
                    return None
                frames_by_batch.append(np.asarray(sorted(set(selected)), dtype=np.int64))
        for b, frames in enumerate(frames_by_batch):
            for joint in setting["joints"]:
                hint[b, frames, joint] = target_joints[b, frames, joint]
                mask[b, frames, joint] = 1.0
        if mask.sum() <= 0:
            return None
        return {"hint": hint, "mask": mask}


    def _g_test(self, loaded_data, control_setting=None, control_rng=None):
        self.model.eval()
        tar_beta = loaded_data["beta"]
        tar_pose = loaded_data["tar_pose"]
        tar_exps = loaded_data["facial_rep"]
        tar_trans = loaded_data["trans"]

        audio_onset = loaded_data["audio_onset"]
        in_word = loaded_data["word"]

        in_x0 = loaded_data["latent_in"]
        in_seed = loaded_data["latent_in"]

        bs, n, j = (
            loaded_data["tar_pose"].shape[0],
            loaded_data["tar_pose"].shape[1],
            self.joints,
        )

        remain = n % 8
        if remain != 0:

            tar_pose = tar_pose[:, :-remain, :]
            tar_beta = tar_beta[:, :-remain, :]
            tar_exps = tar_exps[:, :-remain, :]
            in_x0 = in_x0[
                :, : in_x0.shape[1] - (remain // self.cfg.vqvae_squeeze_scale), :
            ]
            in_seed = in_seed[
                :, : in_x0.shape[1] - (remain // self.cfg.vqvae_squeeze_scale), :
            ]
            in_word = in_word[:, :-remain]
            n = n - remain

        rec_all_upper = []
        rec_all_lower = []
        rec_all_hands = []
        vqvae_squeeze_scale = self.cfg.vqvae_squeeze_scale
        pre_frames_scaled = self.cfg.pre_frames * vqvae_squeeze_scale
        roundt = (n - pre_frames_scaled) // (
            self.cfg.data.pose_length - pre_frames_scaled
        )
        remain = (n - pre_frames_scaled) % (
            self.cfg.data.pose_length - pre_frames_scaled
        )
        round_l = self.cfg.pose_length - pre_frames_scaled
        round_audio = int(round_l / 3 * 5)

        final_n = n - remain
        control_full = None
        if control_setting is not None:
            if self.cfg.model.g_name != "GestureDiffusion":
                raise ValueError("control_eval requires a GestureDiffusion model")
            with torch.no_grad():
                target_joints = self._axis_angle_to_smplx_joints(
                    tar_pose[:, :final_n],
                    tar_trans[:, :final_n],
                    tar_beta[:, :final_n],
                    tar_exps[:, :final_n],
                )[:, :, :55]
                target_root_rot = rc.axis_angle_to_matrix(
                    tar_pose[:, :final_n, :3].reshape(-1, 3)
                ).reshape(bs, final_n, 3, 3)
            control_full = self._build_control_from_target(
                target_joints, control_setting, control_rng, target_root_rot
            )
            if control_full is not None:
                control_full["space"] = control_setting.get("space", "absolute")

        if control_full is not None:
            if bs != 1:
                raise ValueError("Batched control_eval guidance currently requires test batch_size=1")
            audio_chunks, word_chunks, id_chunks, seed_chunks = [], [], [], []
            first_seed = in_seed[:, : self.cfg.pre_frames, :]
            for i in range(0, roundt):
                if audio_onset is not None:
                    audio_chunks.append(
                        audio_onset[
                            :,
                            i * (16000 // 30 * round_l) : (i + 1) * (16000 // 30 * round_l)
                            + 16000 // 30 * self.cfg.pre_frames * vqvae_squeeze_scale,
                        ]
                    )
                if in_word is not None:
                    word_chunks.append(
                        in_word[
                            :,
                            i * round_l : (i + 1) * round_l
                            + self.cfg.pre_frames * vqvae_squeeze_scale,
                        ]
                    )
                id_chunks.append(
                    loaded_data["tar_id"][
                        :, i * round_l : (i + 1) * round_l + self.cfg.pre_frames
                    ]
                )
                seed_chunks.append(torch.zeros_like(first_seed) if i > 0 else first_seed)

            hint_chunks, mask_chunks = [], []
            for i in range(0, roundt):
                start = i * round_l
                end = start + self.cfg.data.pose_length
                chunk_hint = control_full["hint"][:, start:end].clone()
                chunk_mask = control_full["mask"][:, start:end].clone()
                if i > 0:
                    chunk_mask[:, :pre_frames_scaled] = 0
                hint_chunks.append(chunk_hint)
                mask_chunks.append(chunk_mask)

            hint_batch = torch.cat(hint_chunks, dim=0)
            mask_batch = torch.cat(mask_chunks, dim=0)
            cond_ = {"y": {}}
            cond_["y"]["audio_onset"] = torch.cat(audio_chunks, dim=0) if audio_chunks else None
            cond_["y"]["word"] = torch.cat(word_chunks, dim=0) if word_chunks else None
            cond_["y"]["id"] = torch.cat(id_chunks, dim=0)
            cond_["y"]["seed"] = torch.cat(seed_chunks, dim=0)
            cond_["y"]["style_feature"] = torch.zeros(
                [roundt * bs, 512], device=self.mean_upper.device
            )
            if mask_batch.sum() > 0:
                cond_["y"]["control"] = {
                    "hint": hint_batch,
                    "mask": mask_batch,
                    "iters_early": int(_control_cfg_value(self.cfg, "iters_early", 5)),
                    "iters_late": int(_control_cfg_value(self.cfg, "iters_late", 30)),
                    "late_start": int(_control_cfg_value(self.cfg, "late_start", 300)),
                    "post_iters": int(_control_cfg_value(self.cfg, "post_iters", 0)),
                    "scale": float(_control_cfg_value(self.cfg, "scale", 20.0)),
                    "weight": float(_control_cfg_value(self.cfg, "weight", 1.0)),
                    "active_norm": str(_control_cfg_value(self.cfg, "active_norm", "sqrt")),
                    "chunk_delay": int(_control_cfg_value(self.cfg, "chunk_delay", 0)),
                    "log_every": int(_control_cfg_value(self.cfg, "log_every", 0)),
                    "freeze_root": bool(_control_cfg_value(self.cfg, "freeze_root", True)),
                }
                control_space = control_full.get("space", "absolute")
                cond_["y"]["guidance_fn"] = (
                    lambda x, freeze_root=True, betas=tar_beta[:, 0], round_l=round_l, control_space=control_space, **kwargs:
                    self._latent_delayed_window_joints(
                        x, betas, freeze_root, round_l, control_space, **kwargs
                    )
                )
                cond_["y"]["seed_update_fn"] = (
                    lambda x, seed, first_seed=first_seed:
                    self._update_dynamic_seeds(x, first_seed)
                )

            sample = self.model(cond_)["latents"].squeeze(2).permute(0, 2, 1)
            full_latents = guidance_utils.stitch_chunk_latents(sample, self.cfg.pre_frames)
            rec_all_upper = full_latents[..., :128]
            rec_all_hands = full_latents[..., 128:256]
            rec_all_lower = full_latents[..., 256:]
        else:
            in_audio_onset_tmp = None
            in_word_tmp = None
            last_sample = None
            for i in range(0, roundt):
                if audio_onset is not None:
                    in_audio_onset_tmp = audio_onset[
                        :,
                        i * (16000 // 30 * round_l) : (i + 1) * (16000 // 30 * round_l)
                        + 16000 // 30 * self.cfg.pre_frames * vqvae_squeeze_scale,
                    ]
                if in_word is not None:
                    in_word_tmp = in_word[
                        :,
                        i * round_l : (i + 1) * round_l
                        + self.cfg.pre_frames * vqvae_squeeze_scale,
                    ]

                in_id_tmp = loaded_data["tar_id"][
                    :, i * round_l : (i + 1) * round_l + self.cfg.pre_frames
                ]
                in_seed_tmp = in_seed[
                    :,
                    i
                    * round_l
                    // vqvae_squeeze_scale : (i + 1)
                    * round_l
                    // vqvae_squeeze_scale
                    + self.cfg.pre_frames,
                ]

                if i == 0:
                    in_seed_tmp = in_seed_tmp[:, : self.cfg.pre_frames, :]
                else:
                    in_seed_tmp = last_sample[:, -self.cfg.pre_frames :, :]

                cond_ = {"y": {}}
                cond_["y"]["audio_onset"] = in_audio_onset_tmp
                cond_["y"]["word"] = in_word_tmp
                cond_["y"]["id"] = in_id_tmp
                cond_["y"]["seed"] = in_seed_tmp
                cond_["y"]["style_feature"] = torch.zeros([bs, 512], device=self.mean_upper.device)

                sample = self.model(cond_)["latents"]
                sample = sample.squeeze(2).permute(0, 2, 1)
                last_sample = sample.clone()

                code_dim = self.vq_model_upper.code_dim
                rec_latent_upper = sample[..., :code_dim]
                rec_latent_hands = sample[..., code_dim : code_dim * 2]
                rec_latent_lower = sample[..., code_dim * 2 : code_dim * 3]

                if i == 0:
                    rec_all_upper.append(rec_latent_upper)
                    rec_all_hands.append(rec_latent_hands)
                    rec_all_lower.append(rec_latent_lower)
                else:
                    rec_all_upper.append(rec_latent_upper[:, self.cfg.pre_frames :])
                    rec_all_hands.append(rec_latent_hands[:, self.cfg.pre_frames :])
                    rec_all_lower.append(rec_latent_lower[:, self.cfg.pre_frames :])

            rec_all_upper = torch.cat(rec_all_upper, dim=1)
            rec_all_hands = torch.cat(rec_all_hands, dim=1)
            rec_all_lower = torch.cat(rec_all_lower, dim=1)

        if isinstance(rec_all_upper, list):
            rec_all_upper = torch.cat(rec_all_upper, dim=1)
            rec_all_hands = torch.cat(rec_all_hands, dim=1)
            rec_all_lower = torch.cat(rec_all_lower, dim=1)

        rec_all_upper = rec_all_upper * 5
        rec_all_hands = rec_all_hands * 5
        rec_all_lower = rec_all_lower * 5

        rec_upper = self.vq_model_upper.decode_continuous(rec_all_upper)
        rec_hands = self.vq_model_hands.decode_continuous(rec_all_hands)
        rec_lower = self.vq_model_lower.decode_continuous(rec_all_lower)

        rec_trans_v = rec_lower[..., -3:]
        rec_trans_v = rec_trans_v * self.trans_std + self.trans_mean
        rec_trans = torch.zeros_like(rec_trans_v)
        rec_trans = torch.cumsum(rec_trans_v, dim=-2)
        rec_trans[..., 1] = rec_trans_v[..., 1]
        rec_lower = rec_lower[..., :-3]

        rec_upper = rec_upper * self.std_upper + self.mean_upper
        rec_hands = rec_hands * self.std_hands + self.mean_hands
        rec_lower = rec_lower * self.std_lower + self.mean_lower

        n = n - remain
        tar_pose = tar_pose[:, :n, :]
        tar_exps = tar_exps[:, :n, :]
        tar_trans = tar_trans[:, :n, :]
        tar_beta = tar_beta[:, :n, :]

        if hasattr(self.cfg.model, "use_exp") and self.cfg.model.use_exp:
            rec_exps = tar_exps  # fallback to tar_exps since rec_face is not defined
        else:
            rec_exps = tar_exps

        rec_pose_legs = rec_lower[:, :, :54]
        bs, n = rec_pose_legs.shape[0], rec_pose_legs.shape[1]
        rec_pose_upper = rec_upper.reshape(bs, n, 13, 6)
        rec_pose_upper = rc.rotation_6d_to_matrix(rec_pose_upper)  #
        rec_pose_upper = rc.matrix_to_axis_angle(rec_pose_upper).reshape(bs * n, 13 * 3)
        rec_pose_upper_recover = self.inverse_selection_tensor(
            rec_pose_upper, self.joint_mask_upper, bs * n
        )
        rec_pose_lower = rec_pose_legs.reshape(bs, n, 9, 6)
        rec_pose_lower = rc.rotation_6d_to_matrix(rec_pose_lower)

        rec_pose_lower = rc.matrix_to_axis_angle(rec_pose_lower).reshape(bs * n, 9 * 3)
        rec_pose_lower_recover = self.inverse_selection_tensor(
            rec_pose_lower, self.joint_mask_lower, bs * n
        )
        rec_pose_hands = rec_hands.reshape(bs, n, 30, 6)
        rec_pose_hands = rc.rotation_6d_to_matrix(rec_pose_hands)
        rec_pose_hands = rc.matrix_to_axis_angle(rec_pose_hands).reshape(bs * n, 30 * 3)
        rec_pose_hands_recover = self.inverse_selection_tensor(
            rec_pose_hands, self.joint_mask_hands, bs * n
        )
        rec_pose = (
            rec_pose_upper_recover + rec_pose_lower_recover + rec_pose_hands_recover
        )
        rec_pose[:, 66:69] = tar_pose.reshape(bs * n, 55 * 3)[:, 66:69]

        rec_pose = rc.axis_angle_to_matrix(rec_pose.reshape(bs * n, j, 3))
        rec_pose = rc.matrix_to_rotation_6d(rec_pose).reshape(bs, n, j * 6)
        tar_pose = rc.axis_angle_to_matrix(tar_pose.reshape(bs * n, j, 3))
        tar_pose = rc.matrix_to_rotation_6d(tar_pose).reshape(bs, n, j * 6)

        return {
            "rec_pose": rec_pose,
            "rec_exps": rec_exps,
            "rec_trans": rec_trans,
            "tar_pose": tar_pose,
            "tar_exps": tar_exps,
            "tar_beta": tar_beta,
            "tar_trans": tar_trans,
            "control_hint": control_full["hint"] if control_full is not None else None,
            "control_mask": control_full["mask"] if control_full is not None else None,
            "control_space": control_full.get("space", "absolute") if control_full is not None else "absolute",
            "control_setting": control_setting,
        }
