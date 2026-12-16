"""로봇 원격조작 에피소드 기초 품질 검수(QC) 파이프라인.

원본 ALOHA 23개 에피소드의 정상 분포를 먼저 확인한 뒤,
의도적으로 만든 불량 에피소드 3종(프레임 누락, 센서 스파이크, 장시간 정지)을 함께 넣어
PASS / CHECK_NEEDED / FAIL 3단계로 자동 분류되는지 검증한다.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 검수 기준 (50 FPS = 0.02s 기준, 실제 데이터 분포 기반으로 설정)
EXPECTED_DT = 0.02
DT_WARN_THRESHOLD = 0.035      # 1프레임 이상 지연 의심
DT_FAIL_THRESHOLD = 0.06       # 연속 프레임 누락
SPIKE_WARN_THRESHOLD = 0.35    # 프레임 간 급격한 관절 변화 (rad/frame)
SPIKE_FAIL_THRESHOLD = 1.00    # 물리적으로 비정상적인 점프 (rad/frame)
IDLE_STEP_EPS = 1e-3           # 정지 프레임 판정 기준 (L2 norm)
IDLE_WARN_RATIO = 0.50         # 전체 프레임의 50% 이상 정지 시 확인 필요


def inspect_episode(ep_id: str, ep_df: pd.DataFrame) -> dict:
    """단일 에피소드의 품질 지표를 계산하고 PASS / CHECK_NEEDED / FAIL을 판정."""
    timestamps = ep_df["timestamp"].to_numpy(dtype=np.float64)
    actions = np.stack([np.asarray(action, dtype=np.float64) for action in ep_df["action"]])

    n_frames = len(ep_df)
    has_nan = bool(np.isnan(actions).any() or np.isinf(actions).any())

    dts = np.diff(timestamps)
    max_dt = float(dts.max()) if len(dts) > 0 else 0.0
    has_time_reversal = bool((dts <= 0).any()) if len(dts) > 0 else False

    step_diffs = np.abs(np.diff(actions, axis=0))
    max_step_jump = float(step_diffs.max()) if len(step_diffs) > 0 else 0.0

    step_norms = np.linalg.norm(np.diff(actions, axis=0), axis=1)
    idle_ratio = float((step_norms < IDLE_STEP_EPS).mean()) if len(step_norms) > 0 else 1.0

    reasons = []
    status = "PASS"

    # FAIL 조건 (학습에 바로 쓰면 안 되는 명백한 오류)
    if has_nan:
        status = "FAIL"
        reasons.append("nan_or_inf_action")
    if has_time_reversal:
        status = "FAIL"
        reasons.append("timestamp_reversal")
    if max_dt >= DT_FAIL_THRESHOLD:
        status = "FAIL"
        reasons.append(f"frame_drop(max_dt={max_dt:.3f}s)")
    if max_step_jump >= SPIKE_FAIL_THRESHOLD:
        status = "FAIL"
        reasons.append(f"action_spike(max_jump={max_step_jump:.2f})")

    # CHECK_NEEDED 조건 (사람이 직접 영상을 보고 판단해야 할 경계 사례)
    if status != "FAIL":
        if max_dt >= DT_WARN_THRESHOLD:
            status = "CHECK_NEEDED"
            reasons.append(f"dt_jitter(max_dt={max_dt:.3f}s)")
        if max_step_jump >= SPIKE_WARN_THRESHOLD:
            status = "CHECK_NEEDED"
            reasons.append(f"fast_motion(max_jump={max_step_jump:.2f})")
        if idle_ratio >= IDLE_WARN_RATIO:
            status = "CHECK_NEEDED"
            reasons.append(f"high_idle({idle_ratio * 100:.1f}%)")

    return {
        "episode_id": ep_id,
        "n_frames": n_frames,
        "max_dt_sec": round(max_dt, 4),
        "max_step_jump": round(max_step_jump, 4),
        "idle_ratio": round(idle_ratio, 4),
        "status": status,
        "reasons": "; ".join(reasons) if reasons else "-",
    }


def make_synthetic_fault_episodes(base_ep: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """검수 로직 검증용 합성 불량 에피소드 3종 생성."""
    faults = {}

    # 1) 프레임 드랍 (중간 5프레임 삭제 -> dt = 0.12s)
    ep_drop = base_ep.drop(base_ep.index[150:155]).reset_index(drop=True)
    faults["SYNTH_frame_drop"] = ep_drop

    # 2) 센서/통신 스파이크 (단 1프레임에서 관절 값 급튐)
    ep_spike = base_ep.copy().reset_index(drop=True)
    spike_actions = ep_spike["action"].to_numpy(dtype=object).copy()
    spike_action = np.array(spike_actions[200], dtype=np.float32).copy()
    spike_action[3] += 2.5
    spike_actions[200] = spike_action
    ep_spike["action"] = spike_actions
    faults["SYNTH_action_spike"] = ep_spike

    # 3) 장시간 정지 (후반 65% 구간이 멈춤)
    ep_idle = base_ep.copy().reset_index(drop=True)
    idle_actions = ep_idle["action"].to_numpy(dtype=object).copy()
    frozen_action = np.array(idle_actions[140], dtype=np.float32).copy()
    for idx in range(140, len(ep_idle)):
        idle_actions[idx] = frozen_action
    ep_idle["action"] = idle_actions
    faults["SYNTH_long_idle"] = ep_idle

    return faults


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "aloha_sample.parquet")

    records = []
    for ep_num, ep_df in df.groupby("episode_index"):
        if not isinstance(ep_num, (int, np.integer)):
            raise TypeError(f"episode_index must be an integer, got {type(ep_num).__name__}")
        episode_num = int(ep_num)
        records.append(inspect_episode(f"ep_{episode_num:03d}", ep_df))

    base_ep = df[df["episode_index"] == 0].copy()
    for synth_name, synth_df in make_synthetic_fault_episodes(base_ep).items():
        records.append(inspect_episode(synth_name, synth_df))

    report = pd.DataFrame(records)
    report.to_csv(out_dir / "qc_report.csv", index=False)

    print("\n=== Episode Quality Check Summary ===")
    print(report["status"].value_counts().to_string())
    print("\n=== Non-PASS Episodes ===")
    non_pass = report[report["status"] != "PASS"]
    print(non_pass.to_string(index=False) if not non_pass.empty else "None")
    print("\n=== Real Episodes Metric Ranges (ep_000 ~ ep_022) ===")
    real_only = report[report["episode_id"].str.startswith("ep_")]
    print(real_only[["max_dt_sec", "max_step_jump", "idle_ratio"]].describe().round(4))

    # 시각화: max_step_jump vs idle_ratio 산점도 (PASS / CHECK_NEEDED / FAIL)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    palette = {"PASS": "#2563eb", "CHECK_NEEDED": "#d97706", "FAIL": "#dc2626"}
    markers = {"PASS": "o", "CHECK_NEEDED": "s", "FAIL": "X"}

    for status in ["PASS", "CHECK_NEEDED", "FAIL"]:
        sub = report[report["status"] == status]
        if sub.empty:
            continue
        ax.scatter(
            sub["idle_ratio"] * 100,
            sub["max_step_jump"],
            c=palette[status],
            marker=markers[status],
            s=75 if status != "PASS" else 50,
            label=f"{status} ({len(sub)})",
            alpha=0.9,
            zorder=3,
        )

    annotations = {
        "SYNTH_action_spike": ("SYNTH_action_spike (jump=2.51)", (8, -4)),
        "SYNTH_frame_drop": ("SYNTH_frame_drop (max_dt=0.12s)", (8, 8)),
        "SYNTH_long_idle": ("SYNTH_long_idle (idle=64.9%)", (-135, 10)),
    }
    for _, row in report[report["status"] != "PASS"].iterrows():
        label, offset = annotations.get(row["episode_id"], (row["episode_id"], (6, 4)))
        ax.annotate(
            label,
            (row["idle_ratio"] * 100, row["max_step_jump"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xlim(-4, 72)
    ax.set_ylim(-0.1, 2.75)

    ax.axvline(IDLE_WARN_RATIO * 100, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.7, label="Idle warn (50%)")
    ax.axhline(SPIKE_WARN_THRESHOLD, color="#d97706", linestyle=":", linewidth=1.0, alpha=0.7, label="Jump warn (0.35)")
    ax.axhline(SPIKE_FAIL_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Jump fail (1.00)")

    ax.set_title("Robot Episode QC: 3-Tier Status Classification (23 Real + 3 Synthetic Faults)")
    ax.set_xlabel("Idle Frame Ratio (%)")
    ax.set_ylabel("Max Single-Step Action Jump (rad/frame)")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

    chart_path = out_dir / "02_episode_qc_overview.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"\nSaved chart: {chart_path}")


if __name__ == "__main__":
    main()
