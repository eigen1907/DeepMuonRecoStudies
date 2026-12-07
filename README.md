# DeepMuonRecoStudies

HL-LHC(Phase-2, 200 PU) 및 Run-3 환경에서 **CMS `MuonIdProducer` (`muons1stStep`)의 트랙 외삽·매칭 CPU 병목을 머신러닝 사전 필터(`MuonIdONNXProducer`)로 가속**하기 위한 8단계 물리 연구·벤치마크 파이프라인 저장소입니다.

> 상세 물리 원리(10개 CMS 뮤온 기준 표면, Flat CSR HDF5 스키마, Surrogate Propagator + Segment Matcher 정식화)는 [docs/physics_overview.md](docs/physics_overview.md)에 정리되어 있습니다.

---

## 1. 물리 문제 요약

- **병목**: Phase-2 `PU200` 이벤트 하나에는 `MuonIdProducer` 기본 컷(`pT > 0.5 GeV`, `p > 2.5 GeV`, `|η| < 3.0`)을 통과하는 내부 트래커 트랙이 평균 **~1,400개** 존재하지만, 실제 트래커 뮤온(`track_is_trk_muon = 1`)은 **~3–4%** 에 불과합니다.
- **목표**: 각 이벤트의 트랙 `[1, N_trk, 7]`과 뮤온 세그먼트(DT/CSC/ME0 `[1, N_seg, 6]`)를 **단일 패스 ONNX 모델(`opset 17`, `IR <= 8`)** 로 스코어링하여, **실제 트래커 뮤온의 99.9%–99.99%를 보존하면서 비-뮤온 트랙의 85–95%를 사전에 제거**함으로써 `SteppingHelixPropagator` 호출량을 대폭 줄입니다.
- **비교 모델 2축** *(동일 Flat CSR 데이터셋 · 동일 Stage 06/08 지표로 공정 비교)*:
  1. **Attention 기반 (`DeepMuonReco` / `muonly`)**: `LatentCrossAttention` (Perceiver 스타일 크로스 어텐션)
  2. **물리 기반 Surrogate Propagator + Segment Matcher (`studies.propagator`)**:
     - **Stage 1 Propagator** (`ResMLP`): 내부 트랙에서 10개 CMS 기준 뮤온 표면(`MB1–4`, `ME0–4`)으로의 `SteppingHelixPropagator` 전파 결과를 `< 1 cm` 정밀도로 근사
     - **Stage 2 Matcher** (`Top-K 2D` / `CompetitionMLP`): 예측 위치·방향과 실제 DT/CSC/ME0 세그먼트 간 잔차(`dR, dφ, dZ, dDir`) 및 트랙 간 경쟁 피처로 최종 로짓 산출

---

## 2. 8단계 파이프라인 개요

```text
[01_sample]      CMSSW 1-pass RECO + DeepMuonRecoNtuplizer  ──▶  ROOT chunks (Phase-2 MC / Run-3 MC / Run-3 Data)
      │
[02_dataset]     build_csr_h5.py (lzf 압축, 150k/49k/50k)   ──▶  Flat CSR HDF5 (train.h5, val.h5, test.h5)
      │
[03_eval_dataset] 데이터셋 물리 분포·품질 진단               ──▶  CMS 분포 플롯
      │
[04_train]       모델 학습 (configs/experiments/*.yaml)      ──▶  체크포인트 (04_model/<dataset>/<run>/)
      │
[05_predict]     val/test 전체 트랙 추론 점수 생성            ──▶  score HDF5 (05_predict/<dataset>/<model>/)
      │
[06_eval_model]      val WP 캘리브레이션 + test 분류기 CMS 플롯  ──▶  metrics.json + 20장 CMS 플롯
[06_eval_prop_model] 단독 Surrogate Propagator 물리 회귀 검증    ──▶  prop_metrics.json + 잔차/그리드 플롯
      │
[07_export_onnx] 단일 패스 ONNX 변환 + PyTorch/ORT 검증      ──▶  model.onnx + onnx_meta.json
      │
[08_eval_cmssw]  CMSSW base/onnx 점검 + 실제 CPU/GPU 타이밍·검증 ──▶  FastTimerService 결과 + Speedup 플롯
```

---

## 3. 저장소 구조

```text
configs/                        3계층 YAML 설정 (Single Source of Truth: site -> dataset -> experiment)
├── load.sh                     YAML 파싱 후 DMR_* 환경변수 주입 (사이트 자동 감지)
├── sites/                      lxplus.yaml, khu.yaml, uos.yaml (경로·EOS·번들·RAW 기본값)
├── datasets/                   phase2-mc.yaml, run3-mc.yaml, run3-data.yaml (CMSSW·GT·split·Condor 리소스)
└── experiments/
    ├── default.yaml            Attention (LatentCrossAttention) 기본 100 epoch 학습
    ├── sanity.yaml             Attention 빠른 sanity check
    ├── prop_grid.yaml          Propagator 단독 3×3 아키텍처 스케일링 그리드
    └── oracle_matcher_grid.yaml Oracle(CMSSW True) 기반 Matcher 3×3 사전학습 그리드
docs/
└── physics_overview.md         10개 CMS 뮤온 표면, Flat CSR 스키마, Surrogate+Matcher 물리 가이드
metadata/
├── benchmark_groups.json       CMSSW 모듈 그룹 매핑 (MuonId, Tracking, Calo 등)
└── inputs/                     공식 DAS 입력 목록 (Run-3 Data AOD, Premixlib2024)
src/studies/                    재사용 Python 라이브러리 (실행 스크립트 배제)
├── config.py / paths.py / plot_style.py
├── h5_io.py                    Flat CSR(구 vlen 호환) 스트리밍 I/O, NVMe 스테이징, EOS 원자적 업로드
├── eval_dataset.py             Stage 03 데이터셋 분포 진단
├── eval_model.py               Stage 06 WP 캘리브레이션·AUROC·TNR·CMS 공식 플롯 (01_overview/02_preselection/03_mc_truth)
├── benchmark.py                Stage 08 FastTimerService 파싱·비교 플롯
└── propagator/                 Surrogate Propagator + Segment Matcher 코어
    ├── physics.py              10개 CMS 뮤온 표면 기하·인코딩·Oracle 변환
    ├── models.py               ResMLP Propagator
    ├── matchers.py             DeepSets Arbitration + 10-Station Max+Multi Matcher (및 Top-K 2D 기준선)
    ├── export_onnx.py          opset-17 ONNX 변환 & ORT CPU 정합성·지연 검증
    └── pipeline.py             GPU-상주 무캐시 청크 스트리밍 학습·추론 파이프라인
scripts/                        번호순 01~08 단일 진입점
├── setup_env.sh                lxplus PyTorch 번들 언팩 및 output/ -> EOS 연결
├── 01_sample/                  [1] CMSSW Ntuple 생산 (Slurm & HTCondor 1-pass)
├── 02_dataset/                 [2] ROOT → Flat CSR HDF5 변환 (build_csr_h5.py)
├── 03_eval_dataset/            [3] 데이터셋 물리 분포 검증 (plot.py, run.sh)
├── 04_train/                   [4] 모델 학습 (local/, condor/)
├── 05_predict/                 [5] val/test 추론 점수 생성 (predict.py, run.sh)
├── 06_eval_model/              [6] 분류기/E2E 평가(plot.py), 통합 Pareto(plot_summary.py)
├── 06_eval_prop_model/         [6p] 단독 Propagator 물리 평가·그리드 요약(plot.py)
├── 07_export_onnx/             [7] ONNX 변환·검증 (export.py — muonly/propagator 자동 분기)
└── 08_eval_cmssw/              [8] CMSSW base/onnx 점검(check_cmssw.sh) 및 CPU/GPU 벤치마크 (run.sh, condor/submit.py)
output/ -> EOS                  모든 산출물 (01~08 1:1 매핑, 데이터 2단계 / 모델 3단계)
```

---

## 4. 빠른 시작 (lxplus 기준)

### 초기 환경 준비
```bash
uv sync                      # Studies 라이브러리 환경 (.venv)
bash scripts/setup_env.sh    # EOS PyTorch CUDA 번들 언팩 + output/ -> EOS 심볼릭 링크
```

### 단계별 실행 예시
```bash
# [01] 샘플 생산 (CMSSW 빌드 + HTCondor 1-pass Ntuple)
bash scripts/01_sample/setup_cmssw.sh phase2-mc
python3 scripts/01_sample/condor/phase2/submit_phase2.py --yes
python3 scripts/01_sample/condor/run3/submit_data.py --yes
python3 scripts/01_sample/condor/run3/submit_mc.py --yes

# [02] ROOT Ntuple -> Flat CSR HDF5 (manifest 분할 또는 직접 파일 지정)
python3 scripts/02_dataset/build_csr_h5.py --dir output/02_dataset/phase2-mc --splits train val test
python3 scripts/02_dataset/build_csr_h5.py --inputs a.root b.root --output test.h5

# [03] 데이터셋 분포 검증
bash scripts/03_eval_dataset/run.sh phase2-mc

# [04] 모델 학습
bash scripts/04_train/condor/submit.sh --dataset phase2-mc --experiment default                                   # Attention (100ep)
python3 scripts/04_train/condor/submit_propagator.py --dataset phase2-mc --experiment prop_grid --yes             # Propagator 3×3
python3 scripts/04_train/condor/submit_propagator.py --dataset phase2-mc --experiment oracle_matcher_grid --yes   # Oracle DeepSets Matcher (32/64/128)

# [05] 추론 및 [06] 공식 CMS 평가 플롯 (muonly & propagator 동일 명령)
bash scripts/05_predict/run.sh --model output/04_model/phase2-mc/<run> --dataset phase2-mc
python3 scripts/06_eval_model/plot.py --model output/04_model/phase2-mc/<run> --dataset phase2-mc
# 또는 사전 계산된 Stage 05 점수 디렉터리 직접 평가:
python3 scripts/06_eval_model/plot.py --pred-dir output/05_predict/phase2-mc/<model> \
  --dataset phase2-mc --output output/06_eval_model/phase2-mc/<model>
# 단독 Propagator 물리 검증 및 그리드 요약:
python3 scripts/06_eval_prop_model/plot.py --dataset phase2-mc --grid

# [07] ONNX 변환 (muonly / propagator 자동 인식)
python3 scripts/07_export_onnx/export.py --model output/04_model/phase2-mc/<run>

# [08] CMSSW base/onnx 확인 및 CPU/GPU CMSSW 벤치마크
bash scripts/08_eval_cmssw/check_cmssw.sh
RUN=phase2-mc/<model> bash scripts/08_eval_cmssw/run.sh all                              # 로컬 실행
python3 scripts/08_eval_cmssw/condor/submit.py --runs phase2-mc/<model> --events 100 --yes # Condor 병렬
```
