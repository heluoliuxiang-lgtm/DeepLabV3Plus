import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SegMetricHistory:
    """按 epoch 记录的训练/验证指标历史，用于写 CSV + 画图。"""

    epochs: List[int] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)

    train_loss: List[float] = field(default_factory=list)
    train_pacc: List[float] = field(default_factory=list)

    val_loss: List[float] = field(default_factory=list)
    val_pacc: List[float] = field(default_factory=list)
    val_macc: List[float] = field(default_factory=list)
    val_miou: List[float] = field(default_factory=list)
    val_fwiou: List[float] = field(default_factory=list)


class SegMetricsLogger:
    """将每个 epoch 的指标：
    1) 追加写入 exp_dir/metrics.csv
    2) 维护内存中的 history，训练结束后画曲线保存到 exp_dir

    你只需要在 train.py 中：
        logger = SegMetricsLogger(exp_dir)
        ... 每个 epoch 结束后 logger.log_epoch(...)
        ... 训练结束后 logger.save_plots()

    注意：这里假设你的 val_score 是 StreamSegMetrics.get_results() 的输出：
        {
          'Overall Acc': float,
          'Mean Acc': float,
          'FreqW Acc': float,
          'Mean IoU': float,
          ...
        }
    """

    def __init__(self, exp_dir: str, csv_name: str = "metrics.csv"):
        self.exp_dir = exp_dir
        os.makedirs(self.exp_dir, exist_ok=True)

        self.csv_path = os.path.join(self.exp_dir, csv_name)
        self.history = SegMetricHistory()

        # CSV 表头：固定列名，方便后处理
        self.fieldnames = [
            "epoch",
            "lr",
            "train_loss",
            "train_pacc",
            "val_loss",
            "val_pacc",
            "val_macc",
            "val_miou",
            "val_fwiou",
        ]

        # 若 CSV 不存在就创建并写入表头
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    @staticmethod
    def _safe_float(x, default: float = 0.0) -> float:
        try:
            if x is None:
                return default
            return float(x)
        except Exception:
            return default

    def log_epoch(
        self,
        epoch: int,
        lr: float,
        train_loss: float,
        train_pacc: float,
        val_loss: float,
        val_score: Dict[str, float],
    ) -> None:
        """记录一个 epoch 的指标。

        参数：
            epoch:      从 1 开始更直观（你可以传 epoch+1）
            lr:         当前学习率（一般记录 head 的 lr 或 base lr）
            train_loss: 当前 epoch 的平均训练 loss
            train_pacc: 当前 epoch 的像素准确率（忽略 255）
            val_loss:   当前 epoch 的平均验证 loss
            val_score:  StreamSegMetrics.get_results() 返回的 dict
        """

        # 兼容不同 key 命名（以你之前的 StreamSegMetrics 为准）
        val_pacc = self._safe_float(val_score.get("Overall Acc"))
        val_macc = self._safe_float(val_score.get("Mean Acc"))
        val_fwiou = self._safe_float(val_score.get("FreqW Acc"))
        val_miou = self._safe_float(val_score.get("Mean IoU"))

        row = {
            "epoch": int(epoch),
            "lr": self._safe_float(lr),
            "train_loss": self._safe_float(train_loss),
            "train_pacc": self._safe_float(train_pacc),
            "val_loss": self._safe_float(val_loss),
            "val_pacc": val_pacc,
            "val_macc": val_macc,
            "val_miou": val_miou,
            "val_fwiou": val_fwiou,
        }

        # 1) 追加写 CSV（每个 epoch 落盘一次，防止中途崩溃丢数据）
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)

        # 2) 记录到 history（用于画图）
        self.history.epochs.append(int(epoch))
        self.history.lr.append(row["lr"])
        self.history.train_loss.append(row["train_loss"])
        self.history.train_pacc.append(row["train_pacc"])
        self.history.val_loss.append(row["val_loss"])
        self.history.val_pacc.append(row["val_pacc"])
        self.history.val_macc.append(row["val_macc"])
        self.history.val_miou.append(row["val_miou"])
        self.history.val_fwiou.append(row["val_fwiou"])

    def save_plots(self) -> None:
        """训练结束后画 3 张图并保存到 exp_dir。

        1) loss 曲线：train_loss vs val_loss
        2) PAcc 曲线：train_pacc vs val_pacc
        3) val 指标曲线：val_macc / val_miou / val_fwiou
        """
        if len(self.history.epochs) == 0:
            return

        # 这里不强依赖项目里其它画图代码，直接用 matplotlib
        import matplotlib

        # 如果你在服务器/无 GUI 环境跑，强制用 Agg
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = self.history.epochs

        # -------- 1) Loss --------
        plt.figure()
        plt.plot(epochs, self.history.train_loss, label="train_loss")
        plt.plot(epochs, self.history.val_loss, label="val_loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.exp_dir, "loss_curve.png"), dpi=200)
        plt.close()

        # -------- 2) PAcc --------
        plt.figure()
        plt.plot(epochs, self.history.train_pacc, label="train_PAcc")
        plt.plot(epochs, self.history.val_pacc, label="val_PAcc")
        plt.xlabel("epoch")
        plt.ylabel("PAcc")
        plt.title("Pixel Accuracy")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.exp_dir, "pacc_curve.png"), dpi=200)
        plt.close()

        # -------- 3) mAcc / mIoU / FWIoU --------
        plt.figure()
        plt.plot(epochs, self.history.val_macc, label="val_mAcc")
        plt.plot(epochs, self.history.val_miou, label="val_mIoU")
        plt.plot(epochs, self.history.val_fwiou, label="val_FWIoU")
        plt.xlabel("epoch")
        plt.ylabel("score")
        plt.title("Validation Metrics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.exp_dir, "val_metrics_curve.png"), dpi=200)
        plt.close()
