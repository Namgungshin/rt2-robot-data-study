"""RT-2 256-bin Action Tokenization 구현 및 이상치(불량 데이터) 영향 실험.

RT-2 (Brohan et al., 2023)는 연속적인 로봇 행동 값을 각 차원별로 256개의 균등 구간(bin)으로
이산화해 정수 토큰(0~255)으로 변환한다. 이 스크립트는 실제 원격조작(ALOHA) 데이터에서
정상 데이터 대비 소수의 이상치(센서 튐·통신 오류 가정)가 섞였을 때
256-bin 해상도와 복원 오차가 어떻게 변하는지 정량적으로 비교한다.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


NUM_BINS = 256


def tokenize_actions(actions: np.ndarray, low: np.ndarray, high: np.ndarray, num_bins: int = NUM_BINS) -> np.ndarray:
    """연속 행동 값을 [low, high] 범위에서 0 ~ (num_bins - 1) 정수 토큰으로 변환."""
    span = np.where((high - low) == 0, 1.0, high - low)
    clipped = np.clip(actions, low, high)
    scaled = (clipped - low) / span
    tokens = np.floor(scaled * (num_bins - 1) + 0.5).astype(int)
    return np.clip(tokens, 0, num_bins - 1)


def detokenize_actions(tokens: np.ndarray, low: np.ndarray, high: np.ndarray, num_bins: int = NUM_BINS) -> np.ndarray:
    """정수 토큰(0 ~ num_bins - 1)을 연속 행동 값으로 복원."""
    span = high - low
    return low + (tokens / (num_bins - 1)) * span


def evaluate_quantization(
    eval_actions: np.ndarray,
    fit_actions: np.ndarray,
    use_percentile: bool = False,
) -> dict:
    """fit_actions로 bin 범위를 정한 뒤, 정상 구간(eval_actions)의 해상도·복원 오차를 측정."""
    if use_percentile:
        low = np.percentile(fit_actions, 1, axis=0)
        high = np.percentile(fit_actions, 99, axis=0)
    else:
        low = fit_actions.min(axis=0)
        high = fit_actions.max(axis=0)

    tokens = tokenize_actions(eval_actions, low, high)
    reconstructed = detokenize_actions(tokens, low, high)
    abs_error = np.abs(eval_actions - reconstructed)

    used_bins_per_dim = [len(np.unique(tokens[:, d])) for d in range(eval_actions.shape[1])]
    bin_width_per_dim = (high - low) / (NUM_BINS - 1)

    return {
        "low": low,
        "high": high,
        "tokens": tokens,
        "reconstructed": reconstructed,
        "mae": float(abs_error.mean()),
        "max_error": float(abs_error.max()),
        "mean_bin_width": float(bin_width_per_dim.mean()),
        "mean_used_bins": float(np.mean(used_bins_per_dim)),
        "used_bins_per_dim": used_bins_per_dim,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "info.json", encoding="utf-8") as f:
        info = json.load(f)
    motor_names = info["features"]["action"]["names"]["motors"]

    df = pd.read_parquet(data_dir / "aloha_sample.parquet")
    clean_actions = np.stack(df["action"].values).astype(np.float64)

    # 합성 이상치 주입: 전체 9,200프레임 중 5프레임(약 0.05%)에 센서/통신 튐(±10.0) 가정
    rng = np.random.default_rng(seed=42)
    corrupted_actions = clean_actions.copy()
    outlier_idx = rng.choice(len(clean_actions), size=5, replace=False)
    for i, idx in enumerate(outlier_idx):
        sign = 1.0 if i % 2 == 0 else -1.0
        corrupted_actions[idx] += sign * 10.0

    # 세 가지 시나리오 비교 (평가는 항상 정상 데이터 clean_actions 기준)
    res_clean = evaluate_quantization(clean_actions, clean_actions, use_percentile=False)
    res_corrupted_minmax = evaluate_quantization(clean_actions, corrupted_actions, use_percentile=False)
    res_corrupted_pct = evaluate_quantization(clean_actions, corrupted_actions, use_percentile=True)

    summary = pd.DataFrame(
        [
            {
                "scenario": "1. Clean Data (Min-Max 256-bin)",
                "mean_bin_width": round(res_clean["mean_bin_width"], 5),
                "mean_used_bins_of_256": round(res_clean["mean_used_bins"], 1),
                "mae": round(res_clean["mae"], 5),
                "max_error": round(res_clean["max_error"], 5),
            },
            {
                "scenario": "2. +0.05% Outliers (Min-Max 256-bin)",
                "mean_bin_width": round(res_corrupted_minmax["mean_bin_width"], 5),
                "mean_used_bins_of_256": round(res_corrupted_minmax["mean_used_bins"], 1),
                "mae": round(res_corrupted_minmax["mae"], 5),
                "max_error": round(res_corrupted_minmax["max_error"], 5),
            },
            {
                "scenario": "3. +0.05% Outliers (1-99% Percentile Clip)",
                "mean_bin_width": round(res_corrupted_pct["mean_bin_width"], 5),
                "mean_used_bins_of_256": round(res_corrupted_pct["mean_used_bins"], 1),
                "mae": round(res_corrupted_pct["mae"], 5),
                "max_error": round(res_corrupted_pct["max_error"], 5),
            },
        ]
    )

    summary.to_csv(out_dir / "tokenization_summary.csv", index=False)
    print("\n=== RT-2 256-bin Action Tokenization Summary ===")
    print(summary.to_string(index=False))

    # 시각화: (좌) 정상 vs 이상치 혼입 시 대표 관절 복원 궤적 비교, (우) 시나리오별 유효 bin 수 & MAE 비교
    dim = motor_names.index("right_elbow")
    ep0_mask = (df["episode_index"] == 0).values
    t = df.loc[ep0_mask, "timestamp"].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    # Panel A: Episode 0 right_elbow trajectory reconstruction
    axes[0].plot(t, clean_actions[ep0_mask, dim], label="Original Continuous", color="#1f2937", linewidth=2.0)
    axes[0].plot(
        t,
        res_clean["reconstructed"][ep0_mask, dim],
        label="Clean 256-bin (MAE {:.4f})".format(res_clean["mae"]),
        color="#2563eb",
        linestyle="--",
        linewidth=1.5,
    )
    axes[0].step(
        t,
        res_corrupted_minmax["reconstructed"][ep0_mask, dim],
        where="mid",
        label="+0.05% Outlier Min-Max (MAE {:.4f})".format(res_corrupted_minmax["mae"]),
        color="#dc2626",
        linewidth=1.6,
        alpha=0.9,
    )
    axes[0].set_title("Episode 0: right_elbow Reconstruction (256-bin)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Joint Action Value (rad)")
    axes[0].legend(fontsize=8.5, frameon=True)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Panel B: Effective Bins Used (out of 256)
    labels = ["Clean\n(Min-Max)", "+0.05% Outlier\n(Min-Max)", "+0.05% Outlier\n(1-99% Clip)"]
    used_bins = [
        res_clean["mean_used_bins"],
        res_corrupted_minmax["mean_used_bins"],
        res_corrupted_pct["mean_used_bins"],
    ]
    colors = ["#2563eb", "#dc2626", "#16a34a"]
    bars = axes[1].bar(labels, used_bins, color=colors, width=0.52)
    axes[1].set_ylim(0, 280)
    axes[1].axhline(256, color="#6b7280", linestyle="--", linewidth=1.0, label="Max 256 bins")
    axes[1].set_title("Effective Bins Used on Normal Actions (Avg over 14-DoF)")
    axes[1].set_ylabel("Unique Bins Used (out of 256)")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, used_bins):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 6, f"{val:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.suptitle("RT-2 Action Tokenization: Why Unfiltered Outliers Degrade Control Resolution", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    chart_path = out_dir / "01_tokenization_outlier_impact.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"\nSaved chart: {chart_path}")


if __name__ == "__main__":
    main()
