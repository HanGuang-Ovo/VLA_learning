"""Plot ACT training loss from one or more LeRobot terminal logs."""

import argparse
from pathlib import Path
import re


LOG_FREQ = re.compile(r"['\"]log_freq['\"]:\s*(\d+)")
TARGET_STEPS = re.compile(r"\bcfg\.steps=(\d+)")
PROGRESS = re.compile(r"\bTraining:[^|]*\|[^|]*\|\s*(\d+)/(\d+)\s+\[")
LOSS = re.compile(r"\bstep:(\S+)\s+.*?\bloss:(\S+)")


def read_losses(paths: list[Path]) -> dict[int, float]:
    """Recover cumulative steps from logs ordered from the first run to the last."""

    losses: dict[int, float] = {}
    for path in paths:
        interval = 0
        target = start = None
        progress_step = previous = 0
        with path.open(encoding="utf-8") as log:
            for line in log:
                if match := LOG_FREQ.search(line):
                    interval = int(match[1])
                if match := TARGET_STEPS.search(line):
                    target = int(match[1])
                    start = None
                if match := PROGRESS.search(line):
                    progress_step = int(match[1])
                    if start is None and target is not None:
                        # 进度条只统计本次启动的更新次数，总目标减去本次总步数就是续训起点。
                        start = target - int(match[2])
                        previous = start
                        # 从旧检查点续训会丢掉它之后的旧分支，曲线也只保留当前训练分支。
                        losses = {step: loss for step, loss in losses.items() if step <= start}

                metric = LOSS.search(line)
                if metric is None:
                    continue
                if metric[1].isdigit():
                    step = int(metric[1])
                elif target is not None and start is not None and interval:
                    # 34K 之类的步数已被日志取整。用进度条和 log_freq 还原累计步数。
                    # 进度条可能稍滞后，真实步数必须晚于上一条 loss 并落在日志间隔的整数倍上。
                    earliest = max(previous + 1, start + progress_step)
                    step = (earliest + interval - 1) // interval * interval
                    if step > target:
                        raise ValueError(f"{path} 的进度与 loss 记录不一致。")
                else:
                    raise ValueError(f"{path} 缺少启动配置或进度条，请提供完整的终端日志。")
                losses[step] = float(metric[2])
                previous = step
    return losses


def plot_losses(losses: dict[int, float], output: Path, smooth: int, linear: bool) -> None:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    steps, values = zip(*sorted(losses.items()))
    steps = np.asarray(steps)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("日志中没有可绘制的有限 loss 值。")
    # 非有限值在曲线上留空。所有有效值都为正时可用对数轴看清后期的细小变化。
    values[~finite] = np.nan
    log_scale = not linear and (values[finite] > 0).all()

    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    try:
        axis.plot(
            steps, values, color="#7997b7", linewidth=1, alpha=0.65,
            marker="o" if len(values) == 1 else None, label="Logged loss",
        )
        if 1 < smooth <= len(values):
            # 每个平滑点由最近 smooth 条日志取平均，横坐标取窗口最后一条记录的步数。
            rolling = np.convolve(values, np.full(smooth, 1 / smooth), mode="valid")
            axis.plot(
                steps[smooth - 1 :], rolling, color="#164574", linewidth=2,
                label=f"Moving average ({smooth} records)",
            )
        if log_scale:
            axis.set_yscale("log")
        axis.set_title("ACT training loss", loc="left", fontweight="bold")
        axis.set_xlabel("Cumulative training step")
        axis.set_ylabel("Loss (log scale)" if log_scale else "Loss")
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.grid(color="#dce3ea", linewidth=0.7)
        axis.legend(frameon=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=170)
    finally:
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="LeRobot logs in chronological order")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs/act_loss.png")
    parser.add_argument("--smooth", type=int, default=10, help="moving average window in log records")
    parser.add_argument("--linear", action="store_true", help="use a linear loss axis")
    args = parser.parse_args()
    if args.smooth < 1:
        parser.error("--smooth 必须至少为 1。")
    try:
        losses = read_losses(args.logs)
        if not losses:
            raise ValueError("日志中没有找到 loss 记录。")
        plot_losses(losses, args.output, args.smooth, args.linear)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("请先在 vla 环境安装 ACT/requirements.txt 中的 Matplotlib。")
    print(f"已保存 {args.output}，共 {len(losses)} 条记录，第 {min(losses)}–{max(losses)} 步。")


if __name__ == "__main__":
    main()
