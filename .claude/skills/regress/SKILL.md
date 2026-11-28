---
name: regress
description: 저장된 tracks·signal CSV로 events → features → rules를 영상별로 다시 돌려, 기준 결과(outputs/_baseline/)와 달라진 파일·행을 보고한다. 영상·GPU는 쓰지 않는다.
argument-hint: "[baseline]"
disable-model-invocation: true
---

판정 파이프라인 회귀 검사. 인자: `$ARGUMENTS` (`baseline`이면 기준 저장, 비어 있으면 기준과 비교)

## 0. 준비
- 레포 루트에서 실행한다. 영상 파일과 GPU 단계(`tracking.track`, `traffic_light.color`)는 돌리지 않는다.
- 파이썬: PATH의 `python`에서 `import cv2, pandas`가 안 되면 `conda env list`로 `geumjjogi-detection` 환경 경로를 찾아 그 안의 python을 쓴다.

## 1. 입력 확인 — 없으면 멈춘다
`outputs/tracks/*.csv`가 하나도 없으면 **아무것도 실행하지 말고** 다음만 안내하고 끝낸다.
- Drive에서 `outputs/tracks/<영상>.csv`를 받아 와야 한다.
- 2단계(적색 정지)까지 보려면 `outputs/signal/<영상>.csv`도 필요하다.
- 영상마다 `configs/site_<영상>.yaml`이 있어야 한다(레포에 있는 목록을 보여 준다).

## 2. 영상별 실행
`outputs/tracks/<영상>.csv`마다(`<영상>` = 파일 이름에서 `.csv` 뺀 것):
- `configs/site_<영상>.yaml`이 없으면 건너뛰고, 건너뛴 영상을 보고에 적는다.
- 아래 순서로 실행한다. 실패한 영상은 오류 끝부분을 보고하고 다음 영상으로 넘어간다.
```
python -m tracking.events --tracks outputs/tracks/<영상>.csv --site configs/site_<영상>.yaml
python -m features.build  --events outputs/events/<영상>.csv --tracks outputs/tracks/<영상>.csv --site configs/site_<영상>.yaml [--signal outputs/signal/<영상>.csv]
python -m rules.rule      --features outputs/features/<영상>.csv --site configs/site_<영상>.yaml
```
- `--signal`은 `outputs/signal/<영상>.csv`가 있을 때만 붙인다.
- 이 단계는 `outputs/{events,features,judged}/`를 다시 쓴다. 세 폴더는 tracks에서 다시 만들 수 있는 산출물이다.

## 3-a. `/regress baseline`
`outputs/events`, `outputs/features`, `outputs/judged`의 이번 영상 CSV를 `outputs/_baseline/{events,features,judged}/`로 복사한다(기존 기준은 덮어쓴다). 저장한 영상 수와 파일 수를 보고한다.

## 3-b. `/regress` (인자 없음)
- `outputs/_baseline/`이 없으면 비교하지 말고 `/regress baseline`을 먼저 하라고 안내한다.
- 있으면 `events`·`features`·`judged`마다 pandas로 기준과 새 결과를 비교해서 보고한다.
  - 한쪽에만 있는 파일
  - 컬럼 추가·삭제
  - 행 수 차이, 값이 달라진 행(행 번호, 컬럼, 기준값 → 새 값). 파일당 최대 20행까지만 보이고 나머지는 개수만 적는다.
  - `judged`는 `ped_result`·`red_result` 판정이 바뀐 이벤트를 먼저, 따로 모아서 보인다.
- 다른 곳이 없으면 "기준과 동일"과 비교한 파일 수를 적는다.
- 비교용 임시 스크립트는 레포 밖(시스템 임시 폴더)에 만들고, 끝나면 지운다.
