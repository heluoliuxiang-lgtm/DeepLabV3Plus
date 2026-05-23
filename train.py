# train.py
# -*- coding: utf-8 -*-
"""
DeepLabV3/DeepLabV3+ 训练脚本（按 epoch 训练，并使用 tqdm 动态进度条显示训练/验证过程）。
"""
import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm  # 用于动态进度条

import network
from utils.engine import (setup_device_and_seed, resolve_num_classes,
                          build_loaders, build_model, build_metrics, build_optimizer, build_scheduler,
                          build_criterion, save_checkpoint, validate, restore_from_checkpoint, format_seg_metrics_line)

from utils.create_exp_folder import create_exp_folder
from utils.seg_metrics_logger import SegMetricsLogger

def main(opts):
    # ---------- 1) 补全 num_classes ----------
    # 如果你没有显式传 --num_classes，就按数据集默认：
    resolve_num_classes(opts)

    # ---------- 2) 设备与随机种子 ----------
    device = setup_device_and_seed(opts)
    print(f"Device: {device}")

    # ---------- 3) 数据集与 DataLoader ----------
    train_dst, val_dst, train_loader, val_loader = build_loaders(opts)
    print(f"Train set: {len(train_dst)}, Val set: {len(val_dst)}")

    # ---------- 3.1) 创建本次实验的文件夹结构：run/train/exp*/weights ----------
    #   exp_dir   : 用来放本次实验的训练日志、图表等（后面可以往这里写曲线图、配置文件）
    #   weights_dir : 用来放 latest / best 的权重文件
    exp_dir, weights_dir = create_exp_folder()
    print(f"[Folder] Experiment dir: {exp_dir}")
    print(f"[Folder] Weights dir   : {weights_dir}")
    # ---------- 3.2) 指标记录器：每个 epoch 写入 exp_dir/metrics.csv，并在训练结束后保存曲线图 ----------
    metrics_logger = SegMetricsLogger(exp_dir)

    # 计算总迭代次数（供 PolyLR 使用）= 训练轮数 * 每个 epoch 的 iteration 数
    if len(train_loader) == 0:
        raise RuntimeError("train_loader 为空，检查数据集路径或划分是否正确。")
    opts.total_itrs = opts.epochs * len(train_loader)

    # ---------- 4) 模型 / 指标 / 优化器 / scheduler / loss ----------
    model = build_model(opts)
    metrics = build_metrics(opts)
    optimizer = build_optimizer(opts, model)
    scheduler = build_scheduler(opts, optimizer)
    criterion = build_criterion(opts)

    # ---------- 5) checkpoint 恢复 ----------
    model, best_score, cur_itrs, start_epoch = restore_from_checkpoint(
        opts=opts,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
    )

    # ---------- 6) DataParallel + to(device) ----------
    model = nn.DataParallel(model)
    model.to(device)

    # --------------------------
    # 7) 训练主循环（按 epoch）
    # --------------------------
    best_epoch = start_epoch  # 记录最优 mIoU 出现的 epoch（1-based 会用 epoch+1）
    best_ckpt_path = None  # 记录最优权重的保存路径
    for epoch in range(start_epoch, opts.epochs):
        # 每个epoch开始前，把模型切到“训练模式”（启用 BN、Dropout 的训练行为）
        model.train()

        # 统计本 epoch 的训练信息
        epoch_loss = 0.0  # 累计当前 epoch 中所有 batch 的 loss 之和
        correct_pixels = 0  # 累计预测正确的像素数（忽略 label=255 的像素）
        total_pixels = 0  # 累计参与统计的像素总数（label != 255）
        num_batches = 0  # 当前 epoch 已经跑了多少个 batch

        # tqdm 进度条显示当前 epoch 的训练进度
        # iterable=train_loader：迭代的是训练集 DataLoader
        # total=len(train_loader)：进度条总步数 = 该 epoch 中 batch 数
        # desc：进度条左侧标题，例如 "epoch 1/50"
        # ncols：进度条在控制台的宽度（可以根据自己终端宽度调节）
        pbar = tqdm(
            iterable=train_loader,
            total=len(train_loader),
            desc=f"epoch {epoch + 1}/{opts.epochs}",  # 头上的 “epoch 1/20” 样式
            ncols=100,
        )

        # 一个 epoch 内按 batch 遍历训练集
        for images, labels in pbar:
            cur_itrs += 1  # 全局迭代步数 +1（方便保存 ckpt 和恢复训练）
            num_batches += 1  # 该 epoch 内的 batch 计数 +1

            # 把数据搬到对应设备（GPU / CPU），并设定数据类型
            images = images.to(device, dtype=torch.float32)  # 图像用 float32
            labels = labels.to(device, dtype=torch.long)  # 标签是类别 id，用 long

            # --------- 前向 + 反向 + 更新参数 ---------
            optimizer.zero_grad()  # 清空上一轮迭代的梯度
            outputs = model(images)  # 前向传播，得到预测 logits，形状 [N, C, H, W]
            loss = criterion(outputs, labels)  # 计算当前 batch 的损失
            loss.backward()  # 反向传播，计算梯度
            optimizer.step()  # 根据梯度更新模型参数

            # ------- 统计训练 loss（用于进度条和 epoch 平均 loss） -------
            batch_loss = float(loss.detach().cpu().numpy())  # 转成 float，避免张量残留在图里
            epoch_loss += batch_loss  # 累加当前 batch loss

            # ------- 统计像素级准确率（忽略 label=255 的像素）-------
            # 这里在 no_grad 下做统计，避免额外梯度开销
            with torch.no_grad():
                # 取每个像素预测类别：在通道维上取 argmax，得到 [N, H, W]
                preds = outputs.detach().max(dim=1)[1]

                # 有效像素掩码：label=255 的像素是 ignore，不参与准确率计算
                valid_mask = (labels != 255)

                # 统计这一个 batch 有多少有效像素
                total_pixels += valid_mask.sum().item()
                # 在有效像素位置上预测正确的像素数
                correct_pixels += ((preds == labels) & valid_mask).sum().item()

            # 当前 batch 结束后，计算“到目前为止”的平均 loss 和训练像素准确率
            avg_loss = epoch_loss / num_batches
            train_acc = correct_pixels / total_pixels if total_pixels > 0 else 0.0

            # 图像尺寸：这里假设裁剪成方形（H=W），直接取最后一维即可
            size_str = f"{images.shape[-1]}"

            # 更新 tqdm 尾部显示：loss / Acc / Size
            # 类似你 ViT 训练时控制台的动态显示效果
            pbar.set_postfix({
                "loss": f"{avg_loss:.3f}",
                "PAcc": f"{train_acc:.3f}",
                "Size": size_str,
            })

            # 学习率调度器仍然按 iteration 更新（每个 batch 调一次）
            scheduler.step()

        # ------- 每个 epoch 结束后，在验证集上做一次完整 validate -------
        val_score = validate(
            opts=opts,
            model=model,
            loader=val_loader,
            device=device,
            metrics=metrics,
            criterion=criterion,  # 把 loss 函数传进去，这样验证时也能算 val loss
            epoch=epoch + 1,
            total_epochs=opts.epochs,
        )
        print("Validation result: ", format_seg_metrics_line(val_score, use_color=True), "\n")


        # ---------- 记录本 epoch 的 train/val 指标到 CSV ----------
        # 训练平均 loss（按 epoch）
        train_loss_epoch = epoch_loss / max(1, num_batches)
        # 训练像素准确率（你在循环里一直在累计 correct_pixels/total_pixels，这里直接复用）
        train_pacc_epoch = correct_pixels / total_pixels if total_pixels > 0 else 0.0

        # 当前学习率：建议记录 classifier/head 的 lr（你的 optimizer 第 2 组是 classifier）
        # 如果你后面改了 param_groups 顺序，这里相应调整即可
        lr_now = optimizer.param_groups[-1]["lr"]

        # 验证平均 loss：建议从 val_score 里拿（需要 validate() 把 Loss 写进去）
        val_loss_epoch = float(val_score.get("Loss", 0.0))

        metrics_logger.log_epoch(
            epoch=epoch + 1,
            lr=lr_now,
            train_loss=train_loss_epoch,
            train_pacc=train_pacc_epoch,
            val_loss=val_loss_epoch,
            val_score=val_score,
        )


        # ------- 保存 latest ckpt（“当前进度”的快照）到当前实验的 weights 下 -------
        latest_path = os.path.join(weights_dir,f"last_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth")
        save_checkpoint(latest_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

        # ------- 若当前验证 Mean IoU 刷新历史最优，则保存 best ckpt 到 weights 下 -------
        if val_score["Mean IoU"] > best_score:
            best_score = val_score["Mean IoU"]
            best_epoch = epoch + 1  # 记录发生在第几个 epoch（1-based）
            best_ckpt_path = os.path.join(
                weights_dir,
                f"best_{opts.model}_os{opts.output_stride}_num{opts.num_classes}.pth",
            )
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, cur_itrs, best_score, model_name=opts.model)

    # 所有 epoch 跑完
    print("Training finished.")

    # ---------- 训练结束：保存曲线图到 exp_dir ----------
    metrics_logger.save_plots()
    print(f"[Plot] Saved curves to: {exp_dir} (loss_curve.png / pacc_curve.png / val_metrics_curve.png)")

    # 如果在本次训练过程中出现过“更好的 mIoU”，打印最优轮次和权重路径
    if best_ckpt_path is not None:
        print(f"[Best] Best mIoU = {best_score:.4f} at epoch {best_epoch}")
        print(f"[Best] Best weights path: {best_ckpt_path}")
    else:
        # 没有超过初始 best_score（例如从一个 best ckpt 续训，但这次训练没刷新）
        print(f"[Best] No new best mIoU in this run. Current best_score = {best_score:.4f}")
        print(f"[Best] Check previous run's best checkpoint if needed.")


if __name__ == "__main__":
    # ---------------- 模型相关 ----------------
    available_models = sorted(
        name for name in network.modeling.__dict__
        if name.islower()
        and not (name.startswith("__") or name.startswith("_"))
        and callable(network.modeling.__dict__[name]))

    # 这里定义“训练脚本”的命令行参数
    parser = argparse.ArgumentParser()
    # ---------------- 训练超参数（按 epoch） ----------------
    parser.add_argument("--data_root", type=str, default="VOCdevkit-2", help="数据集根目录路径")
    parser.add_argument("--num_classes", type=int, default=2, help="类别数（含背景）。不写，写错都会报错")
    parser.add_argument("--model", type=str, default="deeplabv3plus_resnet50", choices=available_models,
                        help="模型名称，对应 network.modeling 里的工厂函数")
    parser.add_argument("--ckpt", type=str,default="weight/best_deeplabv3plus_resnet50_os16_num21.pth", help="用于加载预训练/中断权重")
    parser.add_argument("--continue_training", action="store_true", default=False, help="是否从 ckpt 继续训练（恢复 optimizer/scheduler/cur_itrs）")
    parser.add_argument("--loss_type", type=str, default="cross_entropy", choices=["cross_entropy", "focal_loss"], help="损失函数类型")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减系数（L2 正则），默认 1e-4")
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16], help="编码器输出特征的下采样倍数：8 或 16")
    parser.add_argument("--separable_conv", action="store_true", default=False, help="是否在 ASPP 和 decoder 中使用 depthwise separable conv")
    parser.add_argument("--epochs", type=int, default=50, help="训练总轮数（epoch 数），默认 50")
    parser.add_argument("--lr", type=float, default=0.01, help="基础学习率（backbone 用 0.1*lr，classifier 用 lr）")
    parser.add_argument("--lr_policy", type=str, default="poly",  choices=["poly", "step"], help="学习率策略：poly / step")
    parser.add_argument("--step_size", type=int, default=10000, help="当 lr_policy=step 时，每多少个 iteration 衰减一次学习率")
    parser.add_argument("--batch_size", type=int, default=16, help="训练 batch size")
    parser.add_argument("--val_batch_size", type=int, default=4, help="验证 batch size（VOC + 不 crop 时会被强制改为 1）")
    parser.add_argument("--crop_size", type=int, default=513, help="训练/验证裁剪尺寸（默认 513）")
    parser.add_argument("--crop_val", action="store_true", default=False, help="验证时是否也做 crop（默认 False，为原图评估）")
    parser.add_argument("--gpu_id", type=str, default="0", help="GPU ID（写入 CUDA_VISIBLE_DEVICES）")
    parser.add_argument("--random_seed", type=int, default=1,  help="随机种子，方便复现实验")
    opt = parser.parse_args()
    main(opt)


