# --------------------------------------------------------
# MTLoRA
# GitHub: https://github.com/scale-lab/MTLoRA
# Built upon Swin Transformer (https://github.com/microsoft/Swin-Transformer)
#
# Original file:
# Copyright (c) 2021 Microsoft
# Licensed under the MIT License
# Written by Ze Liu
#
# Modifications:
# Copyright (c) 2024 SCALE Lab, Brown University
# Licensed under the MIT License (see LICENSE for details)
# --------------------------------------------------------


import os
import torch
import torch.distributed as dist
from torch import inf
import errno
import re
from collections import defaultdict

from PIL import Image
import numpy as np
import cv2
import imageio
import scipy.io as sio
import torch.nn.functional as F
from models.lora import map_old_state_dict_weights


def mkdir_if_missing(directory):
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise


def load_checkpoint(config, model, optimizer, lr_scheduler, loss_scaler, logger, backbone=False, quiet=False):
    resume_path = config.MODEL.RESUME if not backbone else config.MODEL.RESUME_BACKBONE
    logger.info(
        f"==============> Resuming form {resume_path}....................")
    if resume_path.startswith('https'):
        checkpoint = torch.hub.load_state_dict_from_url(
            resume_path, map_location='cpu', check_hash=True)
    else:
        checkpoint = torch.load(resume_path, map_location='cpu')

    mtlora = config.MODEL.MTLORA
    mtlora_enabled = mtlora.ENABLED

    skip_decoder = config.TRAIN.SKIP_DECODER_CKPT

    model_state = {k: v for k, v in checkpoint["model"].items(
    ) if not k.startswith("decoders")} if skip_decoder else checkpoint["model"]

    # delete attn_mask since we always re-init it
    attn_mask_keys = [k for k in model_state.keys() if "attn_mask" in k]
    for k in attn_mask_keys:
        del model_state[k]

    if config.MODEL.UPDATE_RELATIVE_POSITION:
        # delete relative_position_index since we always re-init it
        relative_position_index_keys = [
            k for k in model_state.keys() if "relative_position_index" in k]
        for k in relative_position_index_keys:
            del model_state[k]

        # delete relative_coords_table since we always re-init it
        relative_position_index_keys = [
            k for k in model_state.keys() if "relative_coords_table" in k]
        for k in relative_position_index_keys:
            del model_state[k]

        # bicubic interpolate relative_position_bias_table if not match
        relative_position_bias_table_keys = [
            k for k in model_state.keys() if "relative_position_bias_table" in k]
        for k in relative_position_bias_table_keys:
            relative_position_bias_table_pretrained = model_state[k]
            relative_position_bias_table_current = model.state_dict()[k]
            L1, nH1 = relative_position_bias_table_pretrained.size()
            L2, nH2 = relative_position_bias_table_current.size()
            if nH1 != nH2:
                logger.warning(f"Error in loading {k}, passing......")
            else:
                if L1 != L2:
                    # bicubic interpolate relative_position_bias_table if not match
                    S1 = int(L1 ** 0.5)
                    S2 = int(L2 ** 0.5)
                    relative_position_bias_table_pretrained_resized = torch.nn.functional.interpolate(
                        relative_position_bias_table_pretrained.permute(1, 0).view(1, nH1, S1, S1), size=(S2, S2),
                        mode='bicubic')
                    model_state[k] = relative_position_bias_table_pretrained_resized.view(
                        nH2, L2).permute(1, 0)

        # bicubic interpolate absolute_pos_embed if not match
        absolute_pos_embed_keys = [
            k for k in model_state.keys() if "absolute_pos_embed" in k]
        for k in absolute_pos_embed_keys:
            # dpe
            absolute_pos_embed_pretrained = model_state[k]
            absolute_pos_embed_current = model.model_state()[k]
            _, L1, C1 = absolute_pos_embed_pretrained.size()
            _, L2, C2 = absolute_pos_embed_current.size()
            if C1 != C1:
                logger.warning(f"Error in loading {k}, passing......")
            else:
                if L1 != L2:
                    S1 = int(L1 ** 0.5)
                    S2 = int(L2 ** 0.5)
                    absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.reshape(
                        -1, S1, S1, C1)
                    absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.permute(
                        0, 3, 1, 2)
                    absolute_pos_embed_pretrained_resized = torch.nn.functional.interpolate(
                        absolute_pos_embed_pretrained, size=(S2, S2), mode='bicubic')
                    absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.permute(
                        0, 2, 3, 1)
                    absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.flatten(
                        1, 2)
                    model_state[k] = absolute_pos_embed_pretrained_resized

    if mtlora_enabled:
        mapping = {}
        trainable_layers = []
        if mtlora.QKV_ENABLED:
            trainable_layers.extend(["attn.qkv.weight", "attn.qkv.bias"])
        if mtlora.PROJ_ENABLED:
            trainable_layers.extend(["attn.proj.weight", "attn.proj.bias"])
        if mtlora.FC1_ENABLED:
            trainable_layers.extend(["mlp.fc1.weight", "mlp.fc1.bias"])
        if mtlora.FC2_ENABLED:
            trainable_layers.extend(["mlp.fc2.weight", "mlp.fc2.bias"])
        if mtlora.DOWNSAMPLER_ENABLED:
            trainable_layers.extend(["downsample.reduction.weight"])

        for k, v in model_state.items():
            last_three = ".".join(k.split(".")[-3:])
            prefix = ".".join(k.split(".")[:-3])
            if last_three in trainable_layers:
                weight_bias = last_three.split(".")[-1]
                layer_name = ".".join(last_three.split(".")[:-1])
                mapping[f"{prefix}.{layer_name}.{weight_bias}"] = f"{prefix}.{layer_name}.linear.{weight_bias}"
        if not len(mapping):
            print("No keys needs to be mapped for LoRA")
        model_state = map_old_state_dict_weights(
            model_state, mapping, "", config.MODEL.MTLORA.SPLIT_QKV)
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if not quiet:
        if len(missing) > 0:
            logger.warning("=============Missing Keys==============")
            for k in missing:
                logger.warning(k)
        if len(unexpected) > 0:
            logger.warning("=============Unexpected Keys==============")
            for k in unexpected:
                logger.warning(k)
    max_accuracy = 0.0
    if not config.EVAL_MODE and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint and not skip_decoder:
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        config.defrost()
        config.TRAIN.START_EPOCH = checkpoint['epoch'] + 1
        config.freeze()
        if 'scaler' in checkpoint:
            loss_scaler.load_state_dict(checkpoint['scaler'])
        logger.info(
            f"=> loaded successfully '{resume_path}' (epoch {checkpoint['epoch']})")
        if 'max_accuracy' in checkpoint:
            max_accuracy = checkpoint['max_accuracy']

    del checkpoint
    torch.cuda.empty_cache()
    return max_accuracy


def load_pretrained(config, model, logger):
    logger.info(
        f"==============> Loading weight {config.MODEL.PRETRAINED} for fine-tuning......")
    checkpoint = torch.load(config.MODEL.PRETRAINED, map_location='cpu')
    state_dict = checkpoint['model']

    # delete relative_position_index since we always re-init it
    relative_position_index_keys = [
        k for k in state_dict.keys() if "relative_position_index" in k]
    for k in relative_position_index_keys:
        del state_dict[k]

    # delete relative_coords_table since we always re-init it
    relative_position_index_keys = [
        k for k in state_dict.keys() if "relative_coords_table" in k]
    for k in relative_position_index_keys:
        del state_dict[k]

    # delete attn_mask since we always re-init it
    attn_mask_keys = [k for k in state_dict.keys() if "attn_mask" in k]
    for k in attn_mask_keys:
        del state_dict[k]

    # bicubic interpolate relative_position_bias_table if not match
    relative_position_bias_table_keys = [
        k for k in state_dict.keys() if "relative_position_bias_table" in k]
    for k in relative_position_bias_table_keys:
        relative_position_bias_table_pretrained = state_dict[k]
        relative_position_bias_table_current = model.state_dict()[k]
        L1, nH1 = relative_position_bias_table_pretrained.size()
        L2, nH2 = relative_position_bias_table_current.size()
        if nH1 != nH2:
            logger.warning(f"Error in loading {k}, passing......")
        else:
            if L1 != L2:
                # bicubic interpolate relative_position_bias_table if not match
                S1 = int(L1 ** 0.5)
                S2 = int(L2 ** 0.5)
                relative_position_bias_table_pretrained_resized = torch.nn.functional.interpolate(
                    relative_position_bias_table_pretrained.permute(1, 0).view(1, nH1, S1, S1), size=(S2, S2),
                    mode='bicubic')
                state_dict[k] = relative_position_bias_table_pretrained_resized.view(
                    nH2, L2).permute(1, 0)

    # bicubic interpolate absolute_pos_embed if not match
    absolute_pos_embed_keys = [
        k for k in state_dict.keys() if "absolute_pos_embed" in k]
    for k in absolute_pos_embed_keys:
        # dpe
        absolute_pos_embed_pretrained = state_dict[k]
        absolute_pos_embed_current = model.state_dict()[k]
        _, L1, C1 = absolute_pos_embed_pretrained.size()
        _, L2, C2 = absolute_pos_embed_current.size()
        if C1 != C1:
            logger.warning(f"Error in loading {k}, passing......")
        else:
            if L1 != L2:
                S1 = int(L1 ** 0.5)
                S2 = int(L2 ** 0.5)
                absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.reshape(
                    -1, S1, S1, C1)
                absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.permute(
                    0, 3, 1, 2)
                absolute_pos_embed_pretrained_resized = torch.nn.functional.interpolate(
                    absolute_pos_embed_pretrained, size=(S2, S2), mode='bicubic')
                absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.permute(
                    0, 2, 3, 1)
                absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.flatten(
                    1, 2)
                state_dict[k] = absolute_pos_embed_pretrained_resized

    # check classifier, if not match, then re-init classifier to zero
    head_bias_pretrained = state_dict['head.bias']
    Nc1 = head_bias_pretrained.shape[0]
    Nc2 = model.head.bias.shape[0]
    if (Nc1 != Nc2):
        if Nc1 == 21841 and Nc2 == 1000:
            logger.info("loading ImageNet-22K weight to ImageNet-1K ......")
            map22kto1k_path = f'data/map22kto1k.txt'
            with open(map22kto1k_path) as f:
                map22kto1k = f.readlines()
            map22kto1k = [int(id22k.strip()) for id22k in map22kto1k]
            state_dict['head.weight'] = state_dict['head.weight'][map22kto1k, :]
            state_dict['head.bias'] = state_dict['head.bias'][map22kto1k]
        else:
            torch.nn.init.constant_(model.head.bias, 0.)
            torch.nn.init.constant_(model.head.weight, 0.)
            del state_dict['head.weight']
            del state_dict['head.bias']
            logger.warning(
                f"Error in loading classifier head, re-init classifier head to 0")

    msg = model.load_state_dict(state_dict, strict=False)
    logger.warning(msg)

    logger.info(f"=> loaded successfully '{config.MODEL.PRETRAINED}'")

    del checkpoint
    torch.cuda.empty_cache()


def save_checkpoint(config, epoch, model, max_accuracy, optimizer, lr_scheduler, loss_scaler, logger):
    save_state = {'model': model.state_dict(),
                  'optimizer': optimizer.state_dict(),
                  'lr_scheduler': lr_scheduler.state_dict(),
                  'max_accuracy': max_accuracy,
                  'scaler': loss_scaler.state_dict(),
                  'epoch': epoch,
                  'config': config}

    save_name = f'ckpt_epoch_{epoch}.pth'
    save_path = os.path.join(config.OUTPUT, save_name)
    logger.info(f"{save_path} saving......")
    torch.save(save_state, save_path)
    logger.info(f"{save_path} saved !!!")
    return save_path


def get_grad_norm(parameters, norm_type=2):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(filter(lambda p: p.grad is not None, parameters))
    norm_type = float(norm_type)
    total_norm = 0
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    return total_norm


def auto_resume_helper(output_dir):
    checkpoints = os.listdir(output_dir)
    checkpoints = [ckpt for ckpt in checkpoints if ckpt.endswith('pth')]
    print(f"All checkpoints founded in {output_dir}: {checkpoints}")
    if len(checkpoints) > 0:
        latest_checkpoint = max([os.path.join(output_dir, d)
                                for d in checkpoints], key=os.path.getmtime)
        print(f"The latest checkpoint founded: {latest_checkpoint}")
        resume_file = latest_checkpoint
    else:
        resume_file = None
    return resume_file


def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt


def ampscaler_get_grad_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == inf:
        total_norm = max(p.grad.detach().abs().max().to(device)
                         for p in parameters)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(),
                                                        norm_type).to(device) for p in parameters]), norm_type)
    return total_norm


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                # unscale the gradients of optimizer's assigned params in-place
                self._scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = ampscaler_get_grad_norm(parameters)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def tens2image(tens, transpose=False):
    """Converts tensor with 2 or 3 dimensions to numpy array"""
    im = tens.cpu().detach().numpy()

    if im.shape[0] == 1:
        im = np.squeeze(im, axis=0)
    elif im.shape[-1] == 1:
        im = np.squeeze(im)
    if im.shape[0] == 1:
        im = np.squeeze(im, axis=0)
    if transpose:
        if im.ndim == 3:
            im = im.transpose((1, 2, 0))
    return im


def normalize(arr, t_min=0, t_max=255):
    norm_arr = []
    diff = t_max - t_min
    diff_arr = arr.max() - arr.min()
    for i in arr:
        temp = (((i - arr.min()) * diff) / diff_arr) + t_min
        norm_arr.append(temp)
    res = np.array(norm_arr)
    return res


def save_imgs_mtl(batch_imgs, batch_labels, batch_predictions, path, id):
    import torchvision

    imgs = tens2image(batch_imgs, transpose=True)
    labels = {task: tens2image(label, transpose=True)
              for task, label in batch_labels.items()}
    predictions = {task: tens2image(prediction)
                   for task, prediction in batch_predictions.items()}

    Image.fromarray(normalize(imgs, 0, 255).astype(
        np.uint8)).save(f'{path}/{id}_img.png')

    for task in labels.keys():
        if task == "semseg":
            print(np.sum(labels[task] != 255))
            labels[task] = labels[task] != 255
            predictions[task] = predictions[task] != 225
            batch_imgs = 255 * (batch_imgs - torch.min(batch_imgs)) / \
                (torch.max(batch_imgs) - torch.min(batch_imgs))
            semseg = torchvision.utils.draw_segmentation_masks(
                batch_imgs[0].cpu().detach().to(
                    torch.uint8), batch_predictions[task][0].to(
                    torch.bool), colors="blue", alpha=0.5)
            Image.fromarray(semseg.numpy().transpose((1, 2, 0))
                            ).save(f'{path}/{id}_{task}_pred.png')
            semseg = torchvision.utils.draw_segmentation_masks(
                batch_imgs[0].cpu().detach().to(
                    torch.uint8), batch_labels[task][0].to(
                    torch.bool), colors="blue", alpha=0.5)
            Image.fromarray(semseg.numpy().transpose((1, 2, 0))
                            ).save(f'{path}/{id}_{task}_gt.png')
        else:
            labels[task] = normalize(labels[task], 0, 255)
            predictions[task] = normalize(predictions[task], 0, 255)

            Image.fromarray(labels[task].astype(np.uint8)).save(
                f'{path}/{id}_{task}_gt.png')
            Image.fromarray(predictions[task].astype(np.uint8)).save(
                f'{path}/{id}_{task}_pred.png')


def is_target_parameter(name: str) -> bool:
    """
    パラメータ名が SVD 処理対象かを判定する。
    """
    target_patterns = [
        'attn.proj.weight',
        'mlp.fc1.weight',
        'mlp.fc2.weight',
    ]
    return any(pattern in name for pattern in target_patterns)


def compute_model_svd_subspaces(weight: torch.Tensor, threshold: float) -> dict:
    if weight.dim() != 2:
        raise ValueError("Weight tensor must be 2D for SVD computation.")
    u, s, _ = torch.linalg.svd(weight, full_matrices=False)
    cumulative_variance = torch.cumsum(s ** 2, dim=0) / torch.sum(s ** 2)
    rank = int(torch.sum(cumulative_variance <= threshold).item())
    nullity = min(weight.shape[0], weight.shape[1]) - rank
    if nullity > 0:
        u_space = u[:, :rank]
        u_null_space = u[:, rank:]
    else:
        u_space = torch.empty((weight.shape[0], 0), dtype=u.dtype, device=u.device)
        u_null_space = torch.empty((0, weight.shape[0]), dtype=u.dtype, device=u.device)
    return {"space": u_space, "left_null_space": u_null_space}


def make_subspaces_dict(config):
    resume_path = config.MODEL.RESUME_BACKBONE
    if resume_path.startswith('https'):
        checkpoint = torch.hub.load_state_dict_from_url(
            resume_path, map_location='cpu', check_hash=True)
    else:
        checkpoint = torch.load(resume_path, map_location='cpu')

    skip_decoder = config.TRAIN.SKIP_DECODER_CKPT

    model_state = {k: v for k, v in checkpoint["model"].items(
    ) if not k.startswith("decoders")} if skip_decoder else checkpoint["model"]

    subspaces_dict = {}
    for name, param in model_state.items():
        # if "qkv.weight" in name and param.data.dim() == 2:
        #     w_q, w_k, w_v = torch.chunk(param.data, 3, dim=0)
        #     for suffix, w in zip(["query", "key", "value"], [w_q, w_k, w_v]):
        #         # example: "layer1.attn.qkv.weight" → "layer1.attn.query.weight"
        #         new_name = name.replace("qkv", suffix)
        #         subspaces_dict[new_name] = compute_model_svd_subspaces(w, config.MODEL.MTLORA.SC_THRESHOLD)
        if is_target_parameter(name) and param.data.dim() == 2:
            subspaces_dict[name] = compute_model_svd_subspaces(param.data, config.MODEL.MTLORA.SC_THRESHOLD)

    return subspaces_dict


def measure_subspace_separation(subspace_basis_matrix: torch.Tensor) -> tuple:
    subspace_basis_matrix_T = subspace_basis_matrix.transpose(1, 2)  # [N, out_dim, in_dim]
    orth_operator = torch.matmul(subspace_basis_matrix_T, subspace_basis_matrix)
    I_operator = torch.eye(
        subspace_basis_matrix.size(2),
        device=subspace_basis_matrix.device
    ).expand(subspace_basis_matrix.size(0), -1, -1)
    difference_value = orth_operator - I_operator
    orth_cost = torch.sum(torch.relu(torch.norm(difference_value, p=1, dim=[1, 2]) - 0))

    projection_operator = torch.matmul(subspace_basis_matrix, subspace_basis_matrix_T)
    projection_operator_1 = projection_operator.unsqueeze(1)  # [N, 1, in_dim, in_dim]
    projection_operator_2 = projection_operator.unsqueeze(0)  # [1, N, in_dim, in_dim]
    pairwise_distance = torch.norm(
        projection_operator_1 - projection_operator_2 + 1e-10,
        p='fro', dim=[2, 3]
    )
    subspace_sep_value = 0.5 * torch.norm(pairwise_distance, p=1, dim=[0, 1]) / torch.sqrt(torch.tensor(2.0))

    return subspace_sep_value, orth_cost


def measure_weighted_subspace_separation(lora_list: torch.Tensor, weight_func: str = 'mean') -> torch.Tensor:
    """
    バッチ処理されたLoRA行列間のペアワイズ加重コーダル距離を計算する。

    Args:
        lora_list (torch.Tensor): 形状が [N, n, k] のLoRA行列のスタック。
                                  Nはタスク数、nは入力次元、kはLoRAランク。
        weight_func (str): 重みの計算方法 ('mean' or 'product')。

    Returns:
        torch.Tensor: バッチ全体の加重コーダル距離から計算された単一の損失値。
    """
    num_tasks = lora_list.shape[0]
    if num_tasks < 2:
        return torch.tensor(0.0, device=lora_list.device)

    total_weighted_distance = torch.tensor(0.0, device=lora_list.device)

    # すべてのユニークなペア (i, j) where i < j についてループ
    for i in range(num_tasks):
        for j in range(i + 1, num_tasks):
            A = lora_list[i].float()
            B = lora_list[j].float()

            # kはLoRAランク (部分空間の次元)
            k = A.shape[1]

            # --- 1. 正規直交基底の計算 (SVD経由) ---
            # full_matrices=Falseの方が効率的
            U_A, _, _ = torch.linalg.svd(A, full_matrices=False)
            Q_A = U_A

            U_B, _, _ = torch.linalg.svd(B, full_matrices=False)
            Q_B = U_B

            # --- 2. 主角度と主ベクトルの計算 ---
            C = Q_A.T @ Q_B
            U_c, s_c, V_c_T = torch.linalg.svd(C.float())
            V_c = V_c_T.T

            # 特異値 s_c は主角度の余弦 cos(theta_i)
            cos_thetas = torch.clamp(s_c, -1.0, 1.0)
            thetas_rad = torch.acos(cos_thetas)
            sin2_thetas = torch.sin(thetas_rad)**2

            # 主ベクトル p_i, q_i
            p = Q_A @ U_c
            q = Q_B @ V_c

            # --- 3. 重要度スコアと重みの計算 ---
            s_A = torch.zeros(k, device=A.device)
            s_B = torch.zeros(k, device=A.device)
            for l in range(k):
                s_A[l] = torch.linalg.norm(A.T @ p[:, l])**2
                s_B[l] = torch.linalg.norm(B.T @ q[:, l])**2

            if weight_func == 'mean':
                weights = (s_A + s_B) / 2.0
            elif weight_func == 'product':
                weights = torch.sqrt(s_A * s_B)
            else:
                raise ValueError("weight_funcは 'mean' または 'product' である必要があります。")

            # --- 4. 加重コーダル距離の計算 ---
            numerator = torch.sum(weights * sin2_thetas)
            denominator = torch.sum(weights)

            # ゼロ除算を避ける
            if denominator > 1e-8:
                d_wk_squared = numerator / denominator
                d_wk = torch.sqrt(d_wk_squared)
                total_weighted_distance += d_wk
            # 分母が0の場合、重みが全て0を意味し、寄与は0とする

    # 元の関数の出力形式に合わせて、ペアの総数で正規化することも可能
    # ここでは単純に総和を返す
    num_pairs = num_tasks * (num_tasks - 1) / 2

    # 距離の平均を返す
    return total_weighted_distance / num_pairs


# def compute_subspace_losses(model, config):

#     lora_weights = {name: param for name, param in model.named_parameters(
#     ) if 'lora_tasks_B' in name}

#     head_regex = re.compile(r'\.lora_tasks_B')

#     groups = defaultdict(list)

#     for name, tensor in lora_weights.items():
#         base_name = head_regex.split(name)[0]
#         groups[base_name].append(tensor)

#     device = next(model.parameters()).device
#     total_subspace_sep = torch.zeros((), device=device)
#     total_orth_cost = torch.zeros((), device=device)

#     for base_name, tensors in groups.items():
#         try:
#             lora_list = torch.stack(groups[base_name][:len(config.TASKS)])
#             subspace_sep_value, orth_cost = measure_subspace_separation(lora_list)
#             total_subspace_sep += subspace_sep_value
#             total_orth_cost += orth_cost
#         except RuntimeError as e:
#             raise ValueError(
#                 f"LoRA tensors under key '{base_name}' have inconsistent shapes:"
#                 f" {[t.shape for t in tensors]}"
#             ) from e

#     return total_subspace_sep, total_orth_cost


def compute_subspace_losses(model, target_lora_group, distance_type, weight_func='mean'):
    """
    Computes the subspace separation loss between LoRA matrices in the model.

    Args:
        model: The PyTorch model.
        target_lora_group (str): The target LoRA task group to compute ('encoder', 'decoder', or 'both').
        distance_type (str): The type of distance to compute ('standard' or 'weighted').
        weight_func (str): The weight function to use for weighted distance ('mean' or 'product').
    """
    # Dynamically set the target parameter names and regex based on target_lora_group
    if target_lora_group == 'encoder':
        patterns_to_find = ['lora_tasks_A']
    elif target_lora_group == 'decoder':
        patterns_to_find = ['lora_tasks_B']
    elif target_lora_group == 'both':
        patterns_to_find = ['lora_tasks_A', 'lora_tasks_B']
    else:
        raise ValueError("target_lora_group must be 'encoder', 'decoder', or 'both'.")

    # Collect all LoRA weights that match the specified patterns
    lora_weights = {
        name: param for name, param in model.named_parameters()
        if any(p in name for p in patterns_to_find)
    }

    groups = defaultdict(list)
    for name, tensor in lora_weights.items():
        # Use regex to extract the base layer name
        base_name = name.rsplit('.', 1)[0]
        groups[base_name].append(tensor)

    device = next(model.parameters()).device
    total_subspace_sep = torch.zeros((), device=device)
    total_orth_cost = torch.zeros((), device=device)

    for base_name, tensors in groups.items():
        try:
            # Stack LoRA tensors belonging to the same base layer
            lora_list = torch.stack(tensors)

            if distance_type == 'standard':
                # Call the original function
                if 'lora_tasks_A' in base_name:
                    lora_list = lora_list.transpose(1, 2)
                subspace_sep_value, orth_cost = measure_subspace_separation(lora_list)
                total_subspace_sep += subspace_sep_value
                total_orth_cost += orth_cost
            elif distance_type == 'weighted':
                # Call the new weighted distance function
                if 'lora_tasks_A' in base_name:
                    lora_list = lora_list.transpose(1, 2)
                subspace_sep_value = measure_weighted_subspace_separation(lora_list, weight_func=weight_func)
                total_subspace_sep += subspace_sep_value
                orth_cost = torch.tensor(0.0, device=device)
                total_orth_cost += orth_cost
            else:
                raise ValueError("distance_type must be 'standard' or 'weighted'.")

        except RuntimeError as e:
            raise ValueError(
                f"LoRA tensors under key '{base_name}' have inconsistent shapes:"
                f" {[t.shape for t in tensors]}"
            ) from e

    return total_subspace_sep, total_orth_cost
