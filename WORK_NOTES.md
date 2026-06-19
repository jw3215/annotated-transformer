# Annotated Transformer — 작업 기록 (MPS 환경 세팅 & 패치)

> 작성일: 2026-06-19
> 환경: macOS (Apple Silicon, arm64), `de` AWS profile 등은 무관 / 순수 로컬 작업
> 대상 리포: `harvardnlp/annotated-transformer` (2022 공식 최신, commit `debc9fd`)

---

## 1. 목표

The Annotated Transformer를 Apple Silicon Mac에서 실행 가능하게 만들고,
디바이스(CUDA/MPS/CPU)에 동적으로 대응하도록 패치한다. 최종적으로
`run_model_example`(추론 데모)을 MPS에서 돌리는 것이 목표.

---

## 2. 환경 세팅 (uv)

- venv: `./.venv` (Python 3.11.14, `uv venv --python 3.11`)
- 원본 `requirements.txt`는 **2022년 CUDA 빌드 기준**이라 arm64 Mac에서 그대로 설치 불가
  (`torch==1.11.0+cu113` 등). → **최신 호환 버전으로 완화**해서 설치.

### 설치된 핵심 버전

| 패키지 | 버전 | 비고 |
|--------|------|------|
| torch | 2.2.2 | CPU/MPS 빌드 |
| torchtext | 0.17.2 | torch 2.2.x 호환 |
| torchdata | 0.7.1 | |
| numpy | **1.26.4** | torch가 numpy 1.x로 컴파일됨 → numpy 2.x와 충돌, 다운그레이드 필수 |
| pandas | 2.2.3 | numpy 1.x 호환 위해 핀 |
| spacy | 3.8.14 | |
| altair | 6.2.1 | |
| jupytext | 1.19.3 | py <-> ipynb 변환 |
| portalocker | 3.2.0 | **torchdata 디스크 캐시에 필요** (Multi30k 다운로드 시 ModuleNotFound로 발견) |
| black / flake8 / GPUtil / wandb / jupyter | 최신 | |

### spaCy 언어 모델
- `de_core_news_sm` 3.8.0, `en_core_web_sm` 3.8.0 (de→en 번역 예제용)

### 재설치 방법 (참고)
```bash
cd annotated-transformer
uv venv --python 3.11
uv pip install "torch==2.2.2" "torchtext==0.17.2" "torchdata==0.7.1" \
  "numpy<2" "pandas>=2.0,<2.3" "altair>=5" "spacy>=3.7" "jupytext>=1.16" \
  "portalocker>=2.0.0" flake8 black GPUtil wandb jupyter
.venv/bin/python -m spacy download de_core_news_sm
.venv/bin/python -m spacy download en_core_web_sm
```

---

## 3. 코드 패치 — `the_annotated_transformer.py`

디바이스 우선순위: **CUDA > MPS(Apple Silicon) > CPU**

| # | 위치 | 변경 |
|---|------|------|
| 1 | helper 영역 | `get_device(gpu=0)` 신규 추가. `torch.backends.mps`는 `getattr`로 안전 체크 |
| 2 | `build_vocabulary` | vocab 빌드에서 **깨진 test split 제외** (`train+val+test` → `train+val`). 아래 4-(a) 참고 |
| 3 | `train_worker` | `torch.cuda.set_device`/`.cuda(gpu)` → device 객체 기반 `.to(device)`. NCCL/DDP는 `is_distributed`(CUDA 다중 GPU)일 때만. `GPUtil.showUtilization()`·`torch.cuda.empty_cache()`는 `device.type=="cuda"` 가드. 로그 `[GPU..]` → `[{device}]` |
| 4 | `train_model` (비분산) | `train_worker(0, 1, ...)` → `train_worker(get_device(), 1, ...)` |
| 5 | `load_trained_model` | `get_device()`로 모델 이동, `torch.load(map_location=device)` |
| 6 | `run_model_example` | CPU 하드코딩 제거 → `get_device()`로 데이터로더·모델·추론 디바이스 일치 |

### 설계 포인트
- **분산 학습(NCCL/DDP)은 그대로 보존** — CUDA 다중 GPU 전용. `config["distributed"]=True`일 때만 동작.
  Mac에서는 비분산 single-worker 경로가 자동 선택되어 MPS/CPU에서 돈다.
- **`greedy_decode`는 무수정** — 내부에서 `.type_as(src.data)`로 입력 텐서 device를 따라감.
  모델·데이터만 같은 device면 자동 일치.
- 남은 CUDA 참조는 전부 `get_device()` 내부 / `is_distributed` 분기 / `device.type=="cuda"` 가드 안에만 존재 → Mac에서는 실행 안 됨.

### notebook 반영
- `.py`가 원본(source of truth), `.ipynb`는 jupytext로 생성.
- `make notebook`은 셸 PATH의 jupytext를 찾는데 venv 미활성 시 실패 →
  `source .venv/bin/activate` 후 `make notebook`, 또는 `.venv/bin/jupytext --to ipynb the_annotated_transformer.py` 직접 실행.
- 생성된 노트북: **`the_annotated_transformer.ipynb`** (98KB, 코드만/출력 없음, 패치 반영됨).
- 주의: 리포 원본 노트북 **`AnnotatedTransformer.ipynb`** (7.5MB, 출력 포함)는 **다른 파일이며 패치 미반영**. 둘은 별개.

---

## 4. 검증 결과

### (완료) 디바이스 경로 스모크 테스트
- `get_device() -> mps` 확인
- N=2 작은 모델로 encode / `greedy_decode` / forward+backward 전부 `mps:0`에서 정상 동작
  (loss 계산·gradient 생성 확인)

### (완료) Multi30k 데이터 다운로드
- `portalocker` 설치 후 다운로드 성공: train 29001 / val 1015 쌍
- **(a) test split 손상 확인**: test split은 첫 줄(pair #0)부터
  `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80` 발생.
  `0x80`은 gzip 매직 바이트 → torchtext가 받은 test 파일이 압축 해제 안 된 상태.
  이는 torchtext Multi30k의 알려진 데이터 품질 이슈.
  → vocab 빌드에서 test 제외(패치 #2). 학습/추론 경로는 train/valid만 쓰므로 영향 없음.

### (완료) `run_model_example` 전체 실행 — 2026-06-19 재개 세션
- `run_mps_example.py` 전체 파이프라인이 MPS에서 **exit 0으로 완주**.
- vocab: src=8185 / tgt=6291 (`vocab.pt` 생성, test 제외 패치 정상).
- 학습 1 epoch: loss **7.59 → 4.02**, **validation loss 3.88**, 317.8s(≈5.3분), ~1340 tok/s.
- 추론: `run_model_example(n_examples=3)`가 `mps:0`에서 정상 실행 (model device 확인).
- 산출물: `vocab.pt`(258KB), `multi30k_model_00.pt`·`multi30k_model_final.pt`(각 ~240MB).
- **번역 품질은 의도적으로 낮음** (1 epoch만 학습 → `A man in a is is is on a of a` 식).
  원본은 8 epoch 기준. 본 작업의 목표는 품질이 아니라 **MPS 디바이스 경로 검증**이었고,
  model·data·`greedy_decode`가 끝까지 `mps`에서 일치함을 실증함 → 목표 달성.
- 로그 전문: `run_mps_example.log`.

---

## 5. 재현 방법 (이미 1회 완주, 재실행 가능)

```bash
cd /Users/jongwooshin/scratch/annotated-transformer
.venv/bin/python -u run_mps_example.py
```

> 주의: `vocab.pt`가 이미 있으면 step 2는 캐시 로드(빌드 생략). `multi30k_model_*.pt`는 재실행 시 덮어쓰기됨.
> 품질을 높이려면 `run_mps_example.py`의 `num_epochs`를 8로 올리면 됨 (MPS에서 약 40분 예상).

- `run_mps_example.py`가 하는 일:
  1. `load_tokenizers()` → spaCy de/en
  2. `load_vocab()` → vocab 빌드 후 `vocab.pt` 캐시 (이미 패치되어 test 제외)
  3. `train_model(... num_epochs=1 ...)` → MPS에서 학습, `multi30k_model_final.pt` 생성
  4. `run_model_example(n_examples=3)` → MPS에서 추론
- N=6, d_model=512 풀 모델이라 1 epoch도 MPS에서 수 분 소요 가능.
- 산출물: `vocab.pt`, `multi30k_model_*.pt`, `multi30k_model_final.pt`

### 남은 변수 / 주의
- 학습 후 추론 시 model·data·greedy_decode device 일치는 패치로 보장됨.
- `run_model_example`은 모듈 전역 `vocab_src/vocab_tgt/spacy_de/spacy_en`을 참조하므로
  `run_mps_example.py`에서 `A.vocab_src = ...` 식으로 주입해 둠.

---

## 6.5 Overfitting 스터디 (epoch 20 상한, 2026-06-19)

train_worker에 **epoch별 train/val loss 로깅** 패치 추가 (`EPOCH_SUMMARY epoch=N train_loss=.. val_loss=..`).
이전엔 epoch 평균 train loss를 버리고(`_, train_state`) val loss만 찍었음 → overfitting 판독용으로 둘 다 출력.

20 epoch 상한으로 학습하다 overfitting이 명확해진 epoch 10에서 조기 종료(사전 합의). 곡선:

```
epoch:  0     1     2     3     4     5     6     7     8★    9     10
train: 5.30  3.39  2.53  1.91  1.54  1.32  1.16  1.03  0.93  0.84  0.76   ↓ 계속(암기)
val:   3.90  2.86  2.12  1.76  1.57  1.50  1.46  1.44 [1.428] 1.435 1.448  ↑ 반등
```

- **val 최저 = epoch 8 (1.4281) → overfitting 전환점 = epoch 8→9.** 이후 train↓ / val↑.
- 일반화 갭(val−train): e4 0.03 → e8 0.50 → e10 0.69.
- dropout 0.1 + label smoothing 0.1 정규화로 8 epoch까지 일반화 개선 (원본 노트북 8 epoch와 일치).
- **best 체크포인트 = `multi30k_model_08.pt`** → `infer_best.py`가 이걸 `multi30k_model_final.pt`로 복사 후 추론.
- 학습 속도: ~1340~1398 tok/s (앱 정리로 CPU 여유↑), MPS 서멀 쓰로틀 흔적 없음.

### 번역 품질 (1 epoch → 8 epoch best)
- 1 epoch: `A man in a is is is on a of a` (붕괴)
- 8 epoch: `A man is sleeping on a couch in a green room.` / `Two small black boys playing with plastic bottles and having a lot of fun.` 수준 — 문법·의미 정확.
- `<unk>`는 min_freq=2 제외 희귀토큰(정상), 가끔 반복(`of a mural of a mural`)은 greedy decode 한계.

### 운영 메모
- **학습 중 클램쉘(뚜껑 닫기) 금지** — 상판 방열 막혀 서멀 쓰로틀 → 느려짐. 뚜껑 열고 통풍 확보.
- 장시간 background 학습은 `nohup ... & disown`으로 **완전 detached** 실행 (turn 종료/모니터 중단에 안 죽음).
  run_in_background로 띄운 직전 시도는 epoch 3에서 traceback 없이 종료(메모리 압박/turn 정리 추정) → detached로 해결.
- 자리 비울 때 자동 슬립 방지: `caffeinate -dimsu -w <PID>` (학습 PID 종료 시 자동 해제). 단 lid-close 슬립은 못 막음.
- 메모리 압박 시 OOM-kill 위험 → 무거운 앱 닫아 스왑 여유 확보 (학습 자체 RSS는 ~470MB로 가벼움).

---

## 6. 파일 정리 상태

- 보존: `the_annotated_transformer.py`(패치됨), `the_annotated_transformer.ipynb`(생성됨), `WORK_NOTES.md`(이 문서)
- 스크립트: `run_mps_example.py`(1-epoch 풀 파이프라인), `train_mps_epochs.py N`(N-epoch 학습 전용),
  `infer_best.py [ckpt] [n]`(지정 체크포인트로 추론, default epoch 8)
- 삭제: `_data_check.py`, `_split_check.py`, `_run_mps_example.log` (일회성 점검용)
- 학습 산출물(2026-06-19): `vocab.pt`(258KB), `multi30k_model_00.pt`~`10.pt` + `multi30k_model_final.pt`(=best epoch8 사본, 각 ~240MB),
  로그 `run_mps_example.log`·`train20.log`
  → 대용량 `.pt`는 `.gitignore`의 `*.pt`로 이미 추적 제외됨. `*.log`도 추가 권장.
- venv: `./.venv` (gitignore 확인 필요할 수 있음)
