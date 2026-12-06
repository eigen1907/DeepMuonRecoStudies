# Physics & Architecture Guide

이 문서는 **DeepMuonReco** 연구의 물리적 배경, 데이터 스키마, 그리고 Physics-informed Surrogate Propagator + Segment Matcher 아키텍처를 처음 접하는 물리학자도 바로 이해할 수 있도록 요약한 참고서입니다.

---

## 1. CMS `MuonIdProducer` 병목과 사전 필터링

CMS 재구성(`muons1stStep` / `MuonIdProducer`)은 내부 트래커 트랙(`generalTracks`) 중 다음 기본 운동학 조건을 통과한 모든 트랙을 뮤온 검출기까지 자기장·물질 효과를 고려해 외삽(`SteppingHelixPropagator`)하고 DT/CSC/GEM 세그먼트와 매칭합니다.

- **Preselection (`track_is_good_track == 1`)**:
  $$p_T > 0.5\ \mathrm{GeV}, \quad p > 2.5\ \mathrm{GeV}, \quad |\eta| < 3.0$$
- **신호 정의 (Target)**: `track_is_trk_muon == 1` (CMSSW가 실제로 Tracker Muon으로 식별한 트랙)
- **검증 진리값 (MC Truth)**: `track_is_matched_muon == 1` (`|pdgId| == 13`, `status == 1` TrackingParticle에 매칭된 트랙)
- **운영점 (Working Points)**: Validation 셋(`49,000` events)에서 목표 Signal Efficiency(`95%`, `99%`, `99.5%`, `99.9%`, `99.99%`)를 만족하는 threshold를 캘리브레이션한 뒤, 독립된 Test 셋(`50,000` events)에서 **Background Rejection (TNR)** 과 **Truth Muon Efficiency** 를 측정합니다.

---

## 2. 10개 CMS 기준 뮤온 표면 (Canonical Reference Surfaces)

`DeepMuonRecoNtuplizer`는 모든 good track을 `TrackExtra` 외곽 상태(CMSSW `TrackDetectorAssociator`와 동일 시작점)에서 `SteppingHelixPropagatorAlong`으로 아래 10개 기준 표면에 순차 전파하여 학습 타깃(`track_prop_*`)을 생성합니다.

| 인덱스 | 표면 이름 | 기하 형태 | 기준 좌표 (cm) | 대응 CMS 검출기 스테이션 | 유효 범위 (Fiducial) |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 0 | `MB1_R433.6` | Barrel 실린더 | $R = 433.6$ | DT MB1 | $|z| < 750\ \mathrm{cm}$ |
| 1 | `MB2_R515.6` | Barrel 실린더 | $R = 515.6$ | DT MB2 | $|z| < 750\ \mathrm{cm}$ |
| 2 | `MB3_R623.5` | Barrel 실린더 | $R = 623.5$ | DT MB3 | $|z| < 750\ \mathrm{cm}$ |
| 3 | `MB4_R727.3` | Barrel 실린더 | $R = 727.3$ | DT MB4 | $|z| < 750\ \mathrm{cm}$ |
| 4 | `ME0_Z538.8` | Endcap 디스크 | $|z| = 538.8$ | Phase-2 GEM ME0 | $R < 800\ \mathrm{cm}$ |
| 5 | `ME11_Z602.0` | Endcap 디스크 | $|z| = 602.0$ | CSC ME1/1 | $R < 800\ \mathrm{cm}$ |
| 6 | `ME12_Z695.2` | Endcap 디스크 | $|z| = 695.2$ | CSC ME1/2–1/3 | $R < 800\ \mathrm{cm}$ |
| 7 | `ME2_Z828.0` | Endcap 디스크 | $|z| = 828.0$ | CSC ME2 | $R < 800\ \mathrm{cm}$ |
| 8 | `ME3_Z935.0` | Endcap 디스크 | $|z| = 935.0$ | CSC ME3 | $R < 800\ \mathrm{cm}$ |
| 9 | `ME4_Z1025.0` | Endcap 디스크 | $|z| = 1025.0$ | CSC ME4 | $R < 800\ \mathrm{cm}$ |

*(디스크 부호는 트랙의 초기 $p_z$ 부호를 따릅니다.)*

---

## 3. Physics-informed 2-Stage 아키텍처 (`studies.propagator`)

### Stage 1: Neural Surrogate Propagator (`models.py`, `physics.py`)
- **입력**: CMSSW `MuonIdONNXProducer`가 제공하는 7개 내부 트랙 상태 `(px, py, pz, vx, vy, vz, charge)`
  - 물리 프론트엔드가 $p_T$, $p$, $q/p_T$, $\eta$, $\cos\phi, \sin\phi$, 고조파 $\cos(12\phi), \sin(12\phi)$ (12-섹터 DT/요크 대칭성 반영) 및 정점 좌표를 변환합니다.
- **출력 (표면 $s = 0 \dots 9$ 별)**:
  - 도달 가능성 로짓 (`reach_logit`)
  - 표면 위 2D 위치: Barrel은 $(\Delta\phi, z)$, Endcap은 $(\Delta\phi, R)$ *(초기 트랙 $\phi_0$ 기준 편향각 $\Delta\phi$를 $(\cos\Delta\phi, \sin\Delta\phi)$로 표현해 $\pm\pi$ 경계 불연속 제거)*
  - 국소 진행 방향 단위벡터 $(u_r, u_\phi, u_z)$ 및 공분산 파라미터 $(\log\sigma_1, \log\sigma_2, \rho_{12})$
- **아키텍처 변형**:
  - **`ResMLP`**: 10개 표면을 한 번의 잔차 MLP로 병렬 예측 (최고 추론 속도, ONNX `< 1 MB`)
  - **`DualStepper`**: Barrel(`MB1→MB4`)과 Endcap(`ME0→ME4`)을 물리적으로 순차 스테핑하여 도달 확률의 단조성 위반 0% 보장
- **학습 가중치**: $(p_T, |\eta|)$ 36-bin 역빈도 제곱근(`stratify_power=0.5`) 가중치로 고-$p_T$ 및 Barrel 영역의 희소 트랙까지 고르게 학습

### Stage 2: Learned Segment Matcher (`matchers.py`)
- 각 세그먼트(DT, CSC, ME0)의 글로벌 위치·방향을 가장 가까운 기준 표면(또는 인접 표면)에 투영한 뒤, 모든 `(segment, track)` 쌍에 대해 **연속 메모리 레이아웃 `[N_seg, N_trk]`** 으로 물리 잔차(위치 거리, $\Delta\phi$, $\Delta z$ / $\Delta R$, 방향 내적, Mahalanobis pull)를 계산합니다.
- 각 트랙당 스테이션별 최적 매칭 및 **트랙 간 경쟁 피처(다른 트랙 대비 상대 순위·마진)** 를 포함한 25차원 피처를 추출해 스코어링합니다:
  - **`Top-K 2D`**: 학습 파라미터 없는 순수 기하학 기준선
  - **`CompetitionMLP`**: 경량 MLP(3–4층, 64–128 hidden) + Focal/pos_weight 손실

### End-to-End 단일 패스 ONNX (`export_onnx.py`)
- Stage 1 Propagator + 쌍 기하 잔차 계산 + Stage 2 Matcher 전체를 **단일 ONNX 그래프(`opset 17`, `IR <= 8`)** 로 통합합니다.
- `aten::atan2` 및 `aten::asinh` 등 구형 ONNX Runtime 미지원 연산을 정확 등가 수식으로 치환하여 CMSSW `CMSSW_14_0_9` CPU/CUDA ORT에서 1:1 비트 정합성(`max|PT - ORT| < 1e-4`)을 보장합니다.

---

## 4. 표준 Flat CSR v2 HDF5 데이터 스키마

모든 데이터셋(`phase2-mc`, `run3-mc`, `run3-data` — 각 `150k / 49k / 50k = 249,000` events)은 `lzf + shuffle` 압축 **Flat CSR v2** 형식을 사용합니다.

| 그룹 | 오프셋 키 | 주요 데이터셋 (shape) | 설명 |
| :--- | :--- | :--- | :--- |
| **Event** | — | `event_run`, `event_lumi`, `event_number` `[N_evt]` | 이벤트 식별자 |
| **Track** | `track_offsets` | `track_{pt,eta,phi,px,py,pz,vx,vy,vz,charge,...}` `[N_trk]` | 기본 트랙 상태 + `track_is_good_track`, `track_is_trk_muon`, `track_is_matched_muon`, `track_outer_{vx..pz}` |
| **Propagation** | `track_offsets` | `track_prop_{valid,vx,vy,vz,px,py,pz,err_x,err_y,...}` `[N_trk, 10]` | 10개 기준 표면 전파 타깃 |
| **Segments** | `{dt,csc,gem}_seg_offsets` | `{dt,csc,gem}_seg_{pos,dir}_{x,y,z}`, `*_rawid`, `*_chi2` `[N_seg]` | DT 4D, CSC, ME0 GEM 세그먼트 |
| **Hits** | `{rpc,gem}_hit_offsets` | `{rpc,gem}_hit_pos_{x,y,z}`, `*_rawid`, `*_cls`, `*_bx` `[N_hit]` | RPC 및 GE1/1·GE2/1 히트 |
| **CMSSW Match** | `track_muon_match_offsets` | `track_muon_match_{trk_idx,det_id,subdet,station,...}` `[N_match]` | CMSSW `MuonChamberMatch` 1:1 검증 정보 |

> 이벤트 `e`의 트랙 슬라이스는 `s, t = track_offsets[e], track_offsets[e+1]`로 O(1) 연속 읽기되며, 기존 `DeepMuonReco` 로더(`TrackerTrackSelectionDataset`)도 Flat CSR을 자동 감지해 투명하게 읽습니다.
