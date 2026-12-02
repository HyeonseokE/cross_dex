# cross_dex 구조와 사용법: 이전 방식과 무엇이 달라졌나

기준 시각: 2026-11-24. 대상: `codes/` 아래 코드베이스를 처음 보거나, 이전 방식(각 레포에 직접 구현)에 익숙한 사람.

## 한 줄 요약

**원본 모듈(DexVerse, DexLatent, robot_clip, openpi, Isaac Lab, Bench2Dex)은 고치지 않고 그대로 둔다.
우리가 바꾸거나 더한 것은 전부 `cross_dex` 안의 래퍼(wrapper)와 우리 코드로만 둔다.**

`cross_dex`는 다른 모듈을 담고 있는 저장소가 아니다. 밖에 있는 원본을 `import`해서 상속·교체·감싸는 코드만 들어 있다.

## 1. 무엇이 바뀌었나

| 항목 | 이전 방식 | 지금 (cross_dex) |
|---|---|---|
| 우리 코드 위치 | 각 레포 안에 흩어져 있음 (DexVerse `vr_teleop/`, DexLatent 안 `dexverse_xlvla/`, robot_clip 안 `dexverse_lad/`, DexVerse `baselines/`) | `cross_dex` 한 곳 |
| 원본 수정 | 벤치마크·저자 코드 파일을 직접 고침 | 고치지 않음. 래퍼에서 상속·교체 |
| 벤치마크 fork에 남는 것 | 우리 기능 전체 | "cross_dex를 부르는 한 줄" 수준의 최소 패치 |
| 두 벤치마크 공용 코드 (텔레옵, 리타게팅 설정) | DexVerse용, Bench2Dex용 따로 | 한 벌만 두고 양쪽이 가져다 씀 |
| 버전 관리 | 저자 저장소에는 push 불가 → 변경이 로컬에만 남음 | 우리 저장소(`HyeonseokE/cross_dex`)에 push |
| 원본 업데이트 | 우리 수정과 충돌 | 원본만 갱신하면 됨. 우리 변경은 cross_dex에서만 추적 |
| 재현 코드와 우리 방법 | 한 파일에 섞임 | `baselines/`(재현)와 `ours/`(우리 방법) 분리 |

## 2. 핵심 원칙: 원본은 유지하고 래퍼로 바꾼다

### 2.1 연결 방식

```
codes/dexverse/DexVerse      (시뮬레이터, dev 브랜치)      ─┐
codes/dexverse/DexLatent     (XL-VLA 저자 코드 HandLatent) ─┤
codes/dexverse/robot_clip    (LAD 저자 코드)               ─┼─ import ──▶  codes/cross_dex
codes/dexverse/openpi        (pi0.5 저자 코드)             ─┤              (래퍼 + 우리 코드)
codes/isaaclab               (Isaac Lab)                   ─┤
codes/bench2dex_*            (Bench2Dex fork)              ─┘
```

- 원본은 각자 폴더에 수정 없이 둔다 (저자 코드는 `main` 그대로, 작업은 `dexverse` 브랜치).
- `cross_dex`의 코드는 원본을 `import`한 뒤 필요한 부분만 **상속하거나 교체**한다.
- 원본 파일을 직접 고쳐야만 하는 경우에는 무엇을 왜 고치는지 먼저 합의하고, 허락된 범위만 고친다.

### 2.2 래퍼가 맡는 일

| 래퍼가 구현하는 것 | 예 |
|---|---|
| 손 모델·관절 순서 | `baselines/xlvla/dexverse_xlvla/hands.py` (DexVerse 6손), `hands_dexjoco.py` (DexJoCo-X) |
| 행동 표현 변환 (잠재 ↔ 관절, 손목) | `dexverse_xlvla/wrist.py`, 잠재 공간 학습·디코딩 |
| 데이터셋 변환 | `dexverse_xlvla/make_dataset.py`, `dexverse_lad/build_pairs*.py` |
| 정책·평가 인터페이스 | `dexverse_xlvla/run_eval.py`, `eval_mt.sh`, `pi05/` |
| 시뮬레이터 장치·세션 연결 | `dexverse/adapters/`, `bench2dex/adapters/` |

### 2.3 예시

- **XL-VLA:** `dexverse_xlvla`가 DexLatent의 `HandLatent`를 import해서 DexVerse 손에 맞게 바꾼다. `HandLatent/` 폴더는 한 줄도 고치지 않는다.
- **LAD:** `dexverse_lad`가 `robot_clip`을 import한다. 우리 손실·구조는 `train_cam.Hooks`로 끼워 넣는다.
- **텔레옵:** DexVerse의 `record_demos.py --teleop_device manus`는 `cross_dex.dexverse.adapters.dexverse_integration`을 부르는 한 줄만 가진다.
- **우리 방법:** `ours/`의 코드는 `baselines/`의 재현 코드를 상속하거나 `train_latent.main(parser, trainer_cls, setup)`으로 붙인다. 재현 코드의 기본 동작은 바꾸지 않는다.

### 2.4 이 방식의 결과

- `cross_dex`만 받아서는 실행되지 않는다. 원본 저장소들과 에셋이 옆에 있어야 한다 (4장).
- 원본과 우리 변경의 경계가 분명하다. "논문·저자 코드와 다르게 한 점"은 cross_dex 쪽 diff와 실험 bundle README로 확인한다.

## 3. 폴더 구조

```
cross_dex/                       (저장소 루트, pip install -e 대상)
  cross_dex/                     (import root)
    teleop/                      VR 텔레옵: Manus 장갑 + Quest 3, 캘리브레이션, 손가락 리타게팅 (시뮬레이터 무관)
    dexverse/adapters/           DexVerse 연결부: Isaac Lab 장치, record_demos 통합, 성공 패널, 세션 스크립트
    bench2dex/adapters/          Bench2Dex 연결부: Manus+컨트롤러 입력, 리타게팅 컨트롤러, 세션 스크립트
    dataset/chunk_paired/        손 간 짝 청크 데이터셋 생성
    latent/chunk_latent/         청크 잠재 공간
    baselines/                   비교군 재현 + DexVerse·DexJoCo-X 적용만
      xlvla/dexverse_xlvla/      XL-VLA 래퍼  (원본: codes/dexverse/DexLatent, openpi)
      lad/dexverse_lad/          LAD 래퍼     (원본: codes/dexverse/robot_clip)
      xhand/                     X-Hand 평가
    ours/                        우리 방법 (손실·구조·평가 방식)
      crosshand_dp/              다중 손 DP 학습·평가, 손가락 보정기
      pi05_space/                우리 잠재 공간 위의 pi0.5
      shared_eval/               평가 모델 공유 (DP, pi0.5)
      space_eval/                잠재 공간 평가 지표
      diag/, fc/, wrist_pairs/   진단, 손목 관련 실험
```

### 3.1 어디서 옮겨 왔나

| 지금 위치 | 이전 위치 | 옮긴 시점 |
|---|---|---|
| `teleop/` | DexVerse `vr_teleop/` (dev, 53커밋을 `git subtree split`) | 2026-11-10 |
| `baselines/xlvla/dexverse_xlvla/` | `codes/dexverse/DexLatent/dexverse_xlvla/` | 2026-11-15 |
| `baselines/lad/dexverse_lad/` | `codes/dexverse/robot_clip/dexverse_lad/` | 2026-11-15 |
| `ours/shared_eval/` | `baselines/` 안 `lerobot_dp_shared/` | 2026-11-16 |
| `ours/*` | 재현 코드 안에 섞여 있던 우리 변형 | 2026-11-16 |

### 3.2 아직 옮기지 않은 것 (예정)

| 대상 | 현재 위치 | 옮길 곳 |
|---|---|---|
| 손 간 리타게팅 (SPIDER) | `codes/bench2dex_retarget/retarget` | `cross_dex/retarget/` |
| pkl → LeRobot → HF 파이프라인 | `codes/_setup/bs1_pipeline` | `cross_dex/pipeline/` |
| LeRobot DP 비교군 | `codes/dexverse/DexVerse/baselines/lerobot_dp` | `cross_dex/baselines/` |

## 4. 사용법은 어떻게 바뀌었나

### 4.1 설치

```bash
# 시뮬레이터 환경에 cross_dex를 editable로 설치 (서버에서는 환경 설치 스크립트가 해 준다)
pip install --no-deps -e /workspace/codes/cross_dex
```

필요한 원본·환경·에셋 (cross_dex 저장소에 들어 있지 않음):

| 무엇 | 위치 |
|---|---|
| 원본 코드 | `/workspace/codes/dexverse/{DexVerse,DexLatent,robot_clip,openpi}`, `/workspace/codes/isaaclab` |
| 실행 환경 | `/workspace/envs/dexverse/{main,lerobot,dexlatent,openpi}` (설치: `codes/_setup/envs/dexverse/<env>.sh`) |
| 손 모델 (URDF, 메시) | `/workspace/assets/dexverse/robot_agents/<손>/retarget/`, 추가분 `/workspace/assets/dexverse/xlvla_extra/` |

- 손 URDF·메시는 제3자 자산이라 이 저장소에 두지 않는다. 예외: DexJoCo-X 운동학 URDF(메시 없음, `dexverse_xlvla/dexjoco_urdf/`).
- 경로는 환경변수로 바꿀 수 있다: `DEXVERSE_ROBOT_AGENTS`, `XLVLA_EXTRA_URDF`.

### 4.2 실행 명령

기존 명령은 그대로 동작한다. 옛 위치에 상대 링크를 남겨 두었기 때문이다.

```
codes/dexverse/DexLatent/dexverse_xlvla  ->  ../../cross_dex/cross_dex/baselines/xlvla/dexverse_xlvla
codes/dexverse/robot_clip/dexverse_lad   ->  ../../cross_dex/cross_dex/baselines/lad/dexverse_lad
```

| 작업 | 명령 |
|---|---|
| XL-VLA | `cd /workspace/codes/dexverse/DexLatent && python -m dexverse_xlvla.<모듈>` |
| LAD | `cd /workspace/codes/dexverse/robot_clip && python -m dexverse_lad.<모듈>` |
| 우리 방법 | `python -m cross_dex.ours.<패키지>.<모듈>` |
| DexVerse 텔레옵 | `cross_dex/dexverse/adapters/dexverse_session.sh record --task <Task> --robot_type <rt> --num_demos 50` |
| Bench2Dex 텔레옵 | `cross_dex/bench2dex/adapters/b2d_session.sh record --task scenes/<scene>.yaml` |

- 비교군 패키지 이름을 `cross_dex.baselines.*`로 바꾸지 않은 이유: 저자 패키지(`HandLatent`, `robot_clip`)와 같은 폴더에서 import되는 구조이기 때문이다.

### 4.3 코드를 고칠 때

| 하려는 일 | 고칠 곳 | 고치지 않는 곳 |
|---|---|---|
| 비교군을 DexVerse에 맞추기 | `cross_dex/baselines/<방법>/` | 저자 코드 (`HandLatent/`, `robot_clip/`, `openpi/`) |
| 우리 손실·구조 추가 | `cross_dex/ours/` (재현 코드를 상속) | `cross_dex/baselines/`의 기본 동작 |
| 시뮬레이터 장치·입력 연결 | `cross_dex/{dexverse,bench2dex}/adapters/` | DexVerse·Bench2Dex 본체 |
| 손 리타게팅 설정 | `cross_dex/teleop/retarget/` (한 벌만) | Bench2Dex fork의 `teleop/hand_cfgs` |

- 논문·저자 코드와 다르게 한 점은 실험 bundle README에 이유와 함께 적는다.
- 행동·상태의 의미(오프셋, 스케일, 관절 순서, 절대/상대)는 문서로 짐작하지 않고 시뮬레이터의 action term 객체에서 읽어 확인한 뒤 래퍼를 쓴다.

## 5. 저장소 현황 (2026-11-24)

| 항목 | 상태 |
|---|---|
| 원격 | `https://github.com/HyeonseokE/cross_dex` (공개 상태) |
| 브랜치 | `main` 하나 |
| 쓰기 권한 | 소유자 계정만. 다른 사람은 Collaborators 초대 또는 fork → PR |
| `codes/` 아래 다른 폴더 | 지울 수 있는 것 없음. 모두 cross_dex가 불러 쓰는 원본이거나 별개 용도 |
