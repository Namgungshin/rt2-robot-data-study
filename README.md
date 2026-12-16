# RT-2 논문 정리 & 로봇 행동 데이터 품질 검수 실험

RT-2 논문([arXiv:2307.15818](https://arxiv.org/abs/2307.15818))을 읽고 생긴 질문 — **"VLA가 좋은 행동 데이터를 필요로 한다면, 실제 로봇 원격조작 데이터는 어떤 구조이고 품질 검수가 왜 중요한가?"** — 를 공개 원격조작 데이터셋으로 직접 확인한 기록입니다.

- 논문: *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* (Brohan et al., Google DeepMind, 2023)
- 사용 데이터: Hugging Face [`lerobot/aloha_sim_transfer_cube_human`](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) 샘플 1개 파일 (`file-000.parquet`: 23개 에피소드, 9,200 프레임, 50 FPS, 14-DoF 양팔 원격조작)

---

## 1. RT-2 논문 핵심 정리 (데이터 관점)

### 무엇을 제안했는가
- **VLA (Vision-Language-Action):** 웹 규모 이미지·텍스트로 사전학습된 VLM(PaLI-X, PaLM-E)에 로봇 제어 행동(Action)을 **텍스트 토큰 형태**로 함께 파인튜닝(Co-fine-tuning)해, 시각·언어 이해를 로봇 제어로 바로 연결했습니다.
- **Action Tokenization (256-bin 이산화):** 연속적인 로봇 제어 값(RT-2 원 논문에서는 6-DoF end-effector 변위 + 그리퍼 열림 정도 + 종료 명령)을 각 차원별로 **256개 균등 구간(bin)**으로 나눠 `0~255` 정수 토큰으로 표현합니다. 덕분에 기존 언어 모델 구조를 바꾸지 않고도 행동을 텍스트처럼 예측할 수 있습니다.

### 주목한 한계 (Limitations)
- RT-2는 웹 지식 덕분에 로봇 학습 데이터에서 보지 못한 물체나 기호, 간단한 추론 명령에도 대응했습니다.
- 하지만 **로봇 시연(demonstration) 데이터에 없던 완전히 새로운 물리적 동작(unseen physical motions/skills)까지 새로 익히지는 못했습니다.**
- 즉, 로봇이 할 수 있는 동작의 폭과 정밀도를 넓히려면 결국 **일관되고 품질 높은 로봇 행동 데이터를 수집하고, 불량 데이터를 사전에 걸러내는 과정**이 필수적입니다.

---

## 2. 실험 1: RT-2 256-bin Action Tokenization과 이상치의 영향

`scripts/02_rt2_tokenization_experiment.py`에서 ALOHA 양팔 원격조작 데이터(14-DoF, 9,200프레임)에 RT-2 방식의 256-bin 균등 이산화를 적용했습니다.  
이후 전체 9,200프레임 중 **단 5프레임(약 0.05%)에만 센서·통신 오류를 가정한 합성 이상치(±10.0)를 주입**했을 때, 정상 구간의 제어 해상도가 어떻게 바뀌는지 비교했습니다.

| 시나리오 | 평균 bin 폭 (rad) | 정상 구간 유효 bin 수 (256 중) | 정상 구간 MAE (rad) | 정상 구간 최대 오차 (rad) |
| --- | ---: | ---: | ---: | ---: |
| 1. 정상 데이터 (Min-Max 256-bin) | 0.00348 | **222.0** | 0.00086 | 0.00477 |
| 2. +0.05% 이상치 혼입 (Min-Max 256-bin) | 0.07930 | **12.2** | 0.02184 (25.4배) | 0.04060 |
| 3. +0.05% 이상치 + 1~99% 백분위수 클리핑 | 0.00320 | **219.0** | 0.00116 | 0.30219 |

![RT-2 Action Tokenization Outlier Impact](outputs/01_tokenization_outlier_impact.png)

### 확인한 점
1. **불량 프레임 0.05%가 전체 해상도를 망가뜨린다:** Min-Max 기준 256개 구간을 나눌 때 이상치가 단 몇 건만 섞여도, 정상 동작이 차지하는 유효 bin 수가 **222.0개 → 12.2개**로 급감하고 평균 복원 오차(MAE)가 **약 25배** 커집니다. (왼쪽 그래프의 빨간 계단선처럼 부드러운 관절 움직임이 뚝뚝 끊김)
2. **후처리 클리핑만으로는 한계가 있다:** 1~99% 백분위수 클리핑을 쓰면 평균 오차는 크게 줄지만, 정상 데이터의 끝단 움직임까지 잘려 나가면서 **최대 오차(`0.30219`)**가 오히려 크게 발생합니다.
3. **결론:** 학습 전 후처리에만 의존하기보다, **데이터 수집·검수 단계에서 이상치와 불량 에피소드를 먼저 걸러내는 것**이 가장 확실합니다.

---

## 3. 실험 2: 원격조작 에피소드 3단계 품질 검수 (`PASS` / `CHECK_NEEDED` / `FAIL`)

`scripts/03_episode_quality_check.py`에서 에피소드 단위의 기초 품질 검수 규칙을 만들고, 검수 결과를 **통과(`PASS`) · 확인 필요(`CHECK_NEEDED`) · 실패(`FAIL`)** 3단계로 나눴습니다.  
단순 이진(통과/실패) 판정 대신 경계 사례를 `CHECK_NEEDED`로 분리해, 사람이 영상을 직접 보고 최종 판단할 에피소드가 드러나게 설계했습니다.

### 검수 기준 (50 FPS = 0.02s 기준)
- **`FAIL` (학습 제외):** 결측/무한대 값(`NaN/Inf`), 타임스탬프 역전, 연속 프레임 누락(`max_dt ≥ 0.06s`), 물리적으로 비정상적인 관절 급점프(`max_step_jump ≥ 1.00 rad/frame`)
- **`CHECK_NEEDED` (사람 확인 필요):** 미세한 타임스탬프 지연(`0.035s ≤ max_dt < 0.06s`), 빠른 움직임(`0.35 ≤ max_step_jump < 1.00`), 전체 프레임의 50% 이상 정지(`idle_ratio ≥ 0.50`)

### 검증 결과 (원본 23개 + 합성 불량 3개)
- 원본 23개 에피소드(`ep_000` ~ `ep_022`)는 모두 `max_dt = 0.02s`, `max_step_jump = 0.0902 ~ 0.1505`, `idle_ratio = 0.0% ~ 0.75%` 범위로 **`PASS (23)`** 판정.
- 검증용으로 만든 합성 불량 에피소드 3종은 아래와 같이 의도한 상태로 분리되었습니다.

| 에피소드 ID | 프레임 수 | max_dt (s) | max_step_jump (rad) | idle_ratio | 판정 | 사유 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `SYNTH_frame_drop` | 395 | 0.1200 | 0.1100 | 0.0025 | **FAIL** | `frame_drop(max_dt=0.120s)` |
| `SYNTH_action_spike` | 400 | 0.0200 | 2.5061 | 0.0025 | **FAIL** | `action_spike(max_jump=2.51)` |
| `SYNTH_long_idle` | 400 | 0.0200 | 0.0736 | 0.6491 | **CHECK_NEEDED** | `high_idle(64.9%)` |

![Episode QC Overview](outputs/02_episode_qc_overview.png)

전체 에피소드 결과는 [`outputs/qc_report.csv`](outputs/qc_report.csv)에 저장됩니다.

---

## 4. 한계 및 유의 사항

- **합성 이상치 사용:** 공개 ALOHA 샘플 23개는 이미 정제된 데이터여서, 이상치 영향과 불량 탐지 동작을 확인하기 위해 합성 이상치·불량 에피소드를 주입해 실험했습니다.
- **수치 기반 1차 검수의 범위:** 이 스크립트는 관절·타임스탬프 수치만 검사합니다. 작업 성공 여부(큐브를 실제로 옮겼는지), 카메라 시야 가림, 충돌 같은 시각적 품질은 사람이 검수 플랫폼에서 영상으로 확인해야 합니다.
- **차원 차이:** RT-2 원 논문은 end-effector delta(6-DoF)+그리퍼+종료 명령을 사용했고, 이 실험은 공개 ALOHA 데이터셋의 14-DoF 관절 각도(joint action)에 동일한 256-bin 균등 이산화 원리를 적용했습니다.

---

## 5. 실행 방법

```bash
pip install -r requirements.txt
python3 scripts/01_download_data.py              # 공개 ALOHA 샘플 다운로드 (약 1MB)
python3 scripts/02_rt2_tokenization_experiment.py # 실험 1: 256-bin 토큰화 & 이상치 영향
python3 scripts/03_episode_quality_check.py       # 실험 2: 에피소드 3단계 품질 검수
```

---

## 6. 파일 구조

```text
rt2-robot-data-study/
├── README.md
├── requirements.txt
├── data/
│   └── info.json                              # ALOHA 데이터셋 메타데이터
├── scripts/
│   ├── 01_download_data.py                    # Hugging Face 샘플 다운로드
│   ├── 02_rt2_tokenization_experiment.py      # RT-2 256-bin 이산화 및 이상치 영향 실험
│   └── 03_episode_quality_check.py            # 3단계 에피소드 품질 검수
└── outputs/
    ├── tokenization_summary.csv
    ├── qc_report.csv
    ├── 01_tokenization_outlier_impact.png
    └── 02_episode_qc_overview.png
```
