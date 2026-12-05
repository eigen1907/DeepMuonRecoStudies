# DeepMuonRecoStudies

`DeepMuonReco`(모델 코어), `DeepMuonRecoNtuplizer`(순수 CMSSW 샘플·Ntuple 패키지), `cmssw` fork(ONNX 적용)를 연결해
**샘플 생성 → 데이터셋 구성 → 학습 → 추론·평가 → ONNX 변환 → CMSSW 가속 평가**까지 9단계로 실행하는 파이프라인 저장소다.

## 저장소 구조

```text
configs/                3계층 YAML 설정 (Bash / Python 공용)
├── load.sh             YAML 파싱 후 DMR_* 환경변수로 주입 (사이트 자동 감지)
├── sites/              lxplus.yaml, khu.yaml, uos.yaml (경로·스케줄러·CMSSW 런타임)
├── datasets/           phase2-mc.yaml, run3-mc.yaml, run3-data.yaml (CMSSW·GT·라벨·split)
└── experiments/        default.yaml, 100ep.yaml, sanity.yaml (학습 Hydra 프리셋)
metadata/               버전 관리되는 정적 메타데이터 (benchmark_groups.json, inputs/)
src/studies/            공유 Python 라이브러리
├── config.py           3계층 YAML 로더
├── paths.py            01~09 경로 및 working point 조회 CLI
├── h5_io.py            HDF5 검증·병합, 로컬 NVMe 캐시 스테이징, scored chunk 스트리밍
├── plot_style.py       CMS 스타일 & 컬러바
├── eval_dataset.py     데이터셋 분포·2D 플롯 로직
├── eval_model.py       모델 평가·working point·ROC/eff/rej 플롯 로직
└── benchmark.py        FastTimerService 로그 파싱 및 타이밍 플롯 로직
scripts/
├── setup_env.sh        lxplus용 EOS PyTorch 번들 언팩(--rebuild) 및 output/ 링크 구성
├── 01_sample/          1. 샘플 생성 (setup_cmssw.sh, download_raw.sh, submit.sh, slurm/, condor/)
├── 02_dataset/         2. 데이터셋 생성 (convert_root_to_h5.py, merge_h5.py, build_dataset.sh)
├── 03_eval_dataset/    3. 데이터셋 평가 (plot.py, run.sh)
├── 04_train/           4. 모델 학습 (condor/{submit.sh,worker.sh,job.sub}, local/run.sh)
├── 05_predict/         5. val/test chunk 추론 (predict.py, run.sh)
├── 06_eval_model/      6. 모델 평가 플롯 + metrics.json (plot.py, run.sh)
├── 07_export_onnx/     7. ONNX 변환·검증 + onnx_meta.json (export.py, validate.py, run.sh)
├── 08_cmssw_setup/     8. CMSSW base/onnx 영역 점검·빌드 (check.sh)
└── 09_eval_cmssw/      9. MuonIdProducer vs ONNX 벤치마크·검증·플롯 (run.sh, benchmark_cfg.py, plot.py, validate.py)
output/ -> EOS          모든 산출물 (/eos/user/j/joshin/deepmuonreco/output, 01~09 1:1 매핑)
```

> - `DeepMuonRecoNtuplizer`는 순수 CMSSW 패키지(`Analyzer/`, `Phase2/test/`, `Run3/{python,test}/`)만 유지한다.
> - 모든 `output/<stage>/`는 **데이터셋(`<dataset>`)을 최상위, 그 하위에 캠페인/런(`<run>`)**을 두는 일관된 계층을 사용한다:
>   - `01_sample/<dataset>/`, `02_dataset/<dataset>/`, `03_eval_dataset/<dataset>/`
>   - `04_model/<train_dataset>/<run>/`, `07_onnx/<train_dataset>/<run>/`
>   - `05_predict/<train_dataset>/<run>/<eval_dataset>/`, `06_eval_model/<train_dataset>/<run>/<eval_dataset>/`, `09_eval_cmssw/<train_dataset>/<run>/<eval_dataset>/`
> - HTCondor 이벤트 로그만 EOS FUSE `flock` 충돌을 피하기 위해 AFS의 `.condor_logs/`에 기록한다.

## 초기 환경 준비 (lxplus)

```bash
uv sync                      # Studies 라이브러리·플롯 환경 (.venv)
bash scripts/setup_env.sh    # EOS의 PyTorch CUDA 번들을 /tmp에 풀고 output/ -> EOS 연결
```

## 단계별 실행 요약

### 1. 샘플 생성 (`scripts/01_sample/`)
```bash
bash scripts/01_sample/setup_cmssw.sh phase2-mc   # CMSSW_14_0_9 + DeepMuonRecoNtuplizer
bash scripts/01_sample/download_raw.sh            # 벤치마크용 Phase-2 RAW 1개 검증 다운로드
bash scripts/01_sample/submit.sh run3-mc gensim   # KHU Slurm 대량 생산
```

### 2. 데이터셋 생성 · H5 청크 병합 (`scripts/02_dataset/`)
```bash
# 청크 무결성 검증 (chunks/ 하위 자동 탐색)
uv run python scripts/02_dataset/merge_h5.py --dir output/02_dataset/phase2-mc --verify-only

# /tmp NVMe 스테이징으로 고속 병합 + manifest.json 생성
uv run python scripts/02_dataset/merge_h5.py \
  --dir output/02_dataset/phase2-mc --work-dir /tmp/$USER/h5_merge
```

### 3. 데이터셋 평가 (`scripts/03_eval_dataset/`)
```bash
bash scripts/03_eval_dataset/run.sh phase2-mc
bash scripts/03_eval_dataset/run.sh run3-mc
bash scripts/03_eval_dataset/run.sh run3-data
```

### 4. 모델 학습 (`scripts/04_train/`)
```bash
# lxplus HTCondor GPU (A100 / H100 NVL / H200, bfloat16, 80GB RAM, EOS 직접 읽기)
bash scripts/04_train/condor/submit.sh --experiment default --dry-run
bash scripts/04_train/condor/submit.sh --experiment default
bash scripts/04_train/condor/submit.sh --experiment 100ep
bash scripts/04_train/condor/submit.sh --experiment sanity

# 로컬 멀티GPU (KHU)
bash scripts/04_train/local/run.sh --dataset phase2-mc --experiment 100ep
```

### 5. Predict 생성 (`scripts/05_predict/`)
```bash
bash scripts/05_predict/run.sh --model output/04_model/phase2-mc/<run> --dataset phase2-mc
```

### 6. 모델 결과 평가 (`scripts/06_eval_model/`)
```bash
bash scripts/06_eval_model/run.sh --model output/04_model/phase2-mc/<run> --dataset phase2-mc

# Cross-sample 평가 (훈련 도메인의 working point 재사용)
bash scripts/06_eval_model/run.sh --model output/04_model/phase2-mc/<run> --dataset run3-mc \
  --working-points output/06_eval_model/phase2-mc/<run>/phase2-mc/metrics.json
```

### 7. ONNX 변환 및 수치 검증 (`scripts/07_export_onnx/`)
```bash
bash scripts/07_export_onnx/run.sh --model output/04_model/phase2-mc/<run>
```

### 8. CMSSW ONNX 영역 점검·빌드 (`scripts/08_cmssw_setup/`)
```bash
bash scripts/08_cmssw_setup/check.sh          # 상태·플러그인 확인
bash scripts/08_cmssw_setup/check.sh --build  # scram b -j 8
```

### 9. CMSSW `MuonIdProducer` 비교 평가 (`scripts/09_eval_cmssw/`)
```bash
# baseline + CPU/CUDA nonfilter/filter 5개 모드 실행 및 타이밍 플롯 생성
RUN=phase2-mc/<run> bash scripts/09_eval_cmssw/run.sh all

# 기존 결과에서 타이밍 플롯만 다시 그리기 (승인 시 --cms-label "Simulation Preliminary")
uv run python scripts/09_eval_cmssw/plot.py --run phase2-mc/baseline-01

# validationOutput EDM 물리 일치 및 보존율 검증 (CMSSW 환경)
python3 scripts/09_eval_cmssw/validate.py --run phase2-mc/baseline-01
```
