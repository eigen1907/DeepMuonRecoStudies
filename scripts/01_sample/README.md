# Stage 01: Sample 생산

`DeepMuonRecoNtuplizer`는 순수 CMSSW 패키지(`Analyzer/`, `Phase2/test/`, `Run3/{python,test}/`)만 유지하고,
사이트별 CMSSW 빌드와 Slurm / HTCondor 제출은 이 디렉터리에서 통합 관리한다.

## 1. CMSSW 빌드 (최초 1회)

사이트(`lxplus` / `khu` / `uos`)는 `configs/load.sh`가 자동 감지한다.

```bash
bash scripts/01_sample/setup_cmssw.sh phase2-mc   # CMSSW_14_0_9 + DeepMuonRecoNtuplizer
bash scripts/01_sample/setup_cmssw.sh run3-mc     # CMSSW_14_0_21_patch1 + DeepMuonRecoNtuplizer
```

## 2. Phase-2 RAW 다운로드 (CMSSW 벤치마크용, lxplus → EOS)

```bash
bash scripts/01_sample/download_raw.sh
```

## 3. 대량 샘플 생산 제출 (KHU Slurm)

```bash
# Phase-2 MC
bash scripts/01_sample/submit.sh phase2-mc rereco /path/to/digiraw-files.txt
bash scripts/01_sample/submit.sh phase2-mc ntuple

# Run-3 MC (GEN-SIM + MinBias → premix → digiraw → reco → ntuple)
bash scripts/01_sample/submit.sh run3-mc gensim
bash scripts/01_sample/submit.sh run3-mc minbias
bash scripts/01_sample/submit.sh run3-mc premix
bash scripts/01_sample/submit.sh run3-mc digiraw
bash scripts/01_sample/submit.sh run3-mc reco
bash scripts/01_sample/submit.sh run3-mc ntuple

# Run-3 Data (Muon0 2024CDE, 입력: metadata/inputs/data-run3-muon0-2024cde-v001.txt)
bash scripts/01_sample/submit.sh run3-data --test
bash scripts/01_sample/submit.sh run3-data
```

## 4. 대량 샘플 생산 제출 (CERN lxplus HTCondor, 1-pass / 중간 RECO 미저장)

```bash
# Phase-2 MC (DIGI-RAW → 1-pass RECO + DeepMuonRecoNtuplizer)
python3 scripts/01_sample/condor/phase2/submit_phase2.py --yes

# Run-3 Data (Muon0 AOD → DeepMuonRecoNtuplizer)
python3 scripts/01_sample/condor/run3/submit_data.py --yes

# Run-3 MC (SingleMu GEN-SIM → Premixlib2024 DIGI2RAW → 1-pass RECO + Ntuplizer)
python3 scripts/01_sample/condor/run3/submit_mc.py --yes
```

하위 백엔드 구현은 `slurm/{phase2,run3}/` 및 `condor/{phase2,run3}/`에 있다.
