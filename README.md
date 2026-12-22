# TSC-DP: 에너지 예산 기반 LLM 미세조정 학습 일정 계획 프로그램

에너지 예산(kJ)을 주면 "어느 층의 LoRA를 언제까지 학습할지"를 학습 전에 정해 주는 프로그램입니다.
처음에는 정해진 층을 모두 학습하고, 정해진 시점마다 일부 층을 얼립니다. 한 번 얼린 층은 다시 학습하지 않습니다.

## 구성
| 파일 | 역할 |
|---|---|
| `tsc_dp.py` | 일정 계획기. 아래층부터 얼리는 일정 가운데 최적을 동적 계획법으로 찾습니다 |
| `tsc_subset.py` | 일정 계획기. 얼리는 순서까지 자유롭게 찾습니다(재진입 없는 일정 전수 탐색, 최대 3구간) |
| `tsc_plan_io.py` | 계획 파일(JSON)을 읽고 step 수, 층 수, 에너지, 예산을 다시 확인합니다 |
| `tsc_core.py` | 학습 중 일정에 맞춰 LoRA를 얼리고 원래 가중치에 합칩니다 |
| `train_tsc.py` | 계획대로 LoRA 학습을 실행하고 구간별 에너지를 기록합니다 |
| `tsc_lora.py` | LoRA 붙이기, 층별 관리, 원래 가중치에 합치기, 모델 불러오기 |
| `tsc_data.py` | CommonsenseQA 학습 데이터와 평가 문제 만들기 |
| `tsc_power.py` | NVML로 GPU 전력과 에너지 측정 |
| `test_train.py` | 작은 모델로 LoRA, 동결, 데이터, 전력 계산 검사 (CPU) |
| `test_plan.py` | 계획기와 계획 파일 검사 |

## 빠른 시작 (CPU만 있으면 됩니다)
```bash
pip install numpy
python test_plan.py
python tsc_dp.py --budget_kj 534 --out plan.json
```
결과(`examples/plan_534kJ.json`):
```
0:1,4,8,11,14,18,21,24,28,31;650:28,31;800:31      # 533.76 kJ
```
0 step부터 10개 층을, 650 step부터 28·31층을, 800 step부터 31층만 학습한다는 뜻입니다.

## 에너지 식
```
J/step = c0 + c_chain * d + c_port * L
d = 전체 층 수 - 가장 아래 학습층 번호,  L = 학습 중인 LoRA 층 수
```
기본값 `296.4, 8.56, 8.29`는 LLaMA-2-7B, NVIDIA RTX A6000 한 장(전력 제한 300 W)에서 잰 값입니다.
**모델, GPU, 전력 제한이 다르면 맞지 않습니다.** 직접 재서 `--c0 --c_chain --c_port`로 넣어야 합니다.

학습 가치 곡선(`--bnoise`)은 측정값이 아니라 가정입니다. 계획기의 "최적"은 이 식과 가정, 시간 격자, 최대 구간 수 안에서 **재진입 없는 일정**(한 번 얼린 층을 다시 학습하지 않는 일정) 가운데 최적이라는 뜻입니다. 재진입을 허용하면 더 좋은 일정이 있을 수 있고, 정확도도 보장하지 않습니다.

## 학습 실행
NVIDIA GPU와 LLaMA-2-7B 이용 권한이 필요합니다. 데이터(CommonsenseQA)는 처음 실행할 때 내려받습니다.
```bash
pip install -r requirements.txt
python test_train.py
python train_tsc.py --plan_json plan.json --outdir runs/plan534
```
결과는 `runs/plan534/tsc_result.json`에 저장됩니다. 구간별 실측 에너지, 예측과의 차이, CSQA 검증 정확도가 들어 있습니다.

- 없는 층 번호, 중복된 층, 0 이하이거나 숫자가 아닌 비용은 오류로 거부합니다.
- `--steps`는 `--grid`(기본 50)의 배수여야 합니다. 계획과 학습의 step 수가 다르면 실행되지 않습니다.
- 중단 신호(SIGINT, SIGTERM)를 받으면 현재 step까지의 결과를 저장하고 끝냅니다. 이때 `DONE` 파일은 만들지 않습니다.
- `--clean`은 이전 결과를 `<outdir>.old-<번호>`로 옮겨 두고, 새 학습이 정상으로 끝나야 지웁니다. 결과가 나오기 전에 오류가 나면 원래 자리로 되돌리고, 중간에 멈추면 옮겨 둔 채로 남깁니다.
- LLaMA-2 모델과 CommonsenseQA 데이터는 포함하지 않습니다. 각각의 이용 조건을 따릅니다.

## 라이선스
MIT 라이선스입니다. 전문은 [`LICENSE`](LICENSE)에 있습니다.
