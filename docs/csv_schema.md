# 단계별 CSV 스키마

> **10.30 확정, 11.10 기획서·기술서(11.04) 기준으로 개정, 같은 날 기술서 11.1(11.10) 반영, 1단계를 진입 순간 판정으로 개정(11.10).** 파트 사이의 경계이므로 컬럼을 바꾸면 이 문서를 먼저 고친다.

## 공통 규칙

- 인코딩 **UTF-8 with BOM** (`encoding="utf-8-sig"`, 엑셀에서 한글이 깨지지 않게).
- `video` = 영상 파일 이름에서 확장자를 뺀 것 (예: `A_20261031_0800`). 출력 파일 이름도 `<video>.csv`.
- `cls` 값은 `vehicle` / `motorcycle` / `pedestrian` 셋뿐이다. 차(car)·버스·트럭은 모두 `vehicle`이다 (`configs/detect.yaml`의 `class_map`).
- 시간은 영상 시작부터 초(`_s`), 거리는 m(`_m`), 속도는 m/s(`_mps`).
- 미터 좌표(site에 실측값이 있을 때만, 없으면 빈 칸): 원점 = 횡단보도 **좌상** 모서리, x축 = 좌상→우상(`width_m` 변), y축 = 좌상→좌하(`length_m` 변). 모서리 순서는 `configs/site_example.yaml`.
- 판정 값은 코드에서 `yield` / `no_yield`를 쓴다. 문서에서는 미양보 = 위반 의심으로 부른다(README 용어 대응표).

## 1. tracks — `outputs/tracks/<video>.csv` (`tracking.track`)

한 행 = 한 프레임의 객체 1개. 운전자로 판단한 pedestrian은 이미 빠져 있다.

| 컬럼 | 뜻 |
| --- | --- |
| `frame` | 프레임 번호 |
| `t_s` | 시각 |
| `track_id` | 추적 ID |
| `cls` | 클래스 |
| `coco_cls` | 검출 모델의 원래 클래스 (`car` / `bus` / `truck` / `motorcycle` / `person`. 미세조정 모델은 사람이 `pedestrian`). events에 트랙의 최빈값으로 옮기고, judged의 `vehicle_type`(차·버스·트럭·오토바이)으로 바꾼다 |
| `conf` | 검출 신뢰도 |
| `x1, y1, x2, y2` | 박스 (픽셀) |
| `bx_m, by_m` | 박스 하단 중심점의 미터 좌표. 실측값(`crosswalk.width_m`·`length_m`)이 없으면 비움 |

## 2. events — `outputs/events/<video>.csv` (`tracking.events`)

한 행 = 우회전 이벤트 1건 (vehicle·motorcycle만).

| 컬럼 | 뜻 |
| --- | --- |
| `video`, `event_id`, `track_id`, `cls` | 식별 |
| `coco_cls` | 트랙의 COCO 클래스 최빈값 (`car` / `bus` / `truck` / `motorcycle`) |
| `t_enter_s` | 출구 횡단보도 영역에 진입한 시각 (박스 하단 중심점 기준). 이벤트의 기준 시각 |
| `t_stopline_s` | 정지선(없으면 진입 쪽 횡단보도 앞 기준선)을 통과한 시각. 궤적 전체에서 찾는다 (2단계) |
| `link_track_id` | 끊긴 트랙을 이어 본 이벤트(`link_gap_s`·`link_dist_box`·`merge_size_min`)의 앞 트랙 id. 진입로를 지난 쪽이 이 트랙이고 `track_id`는 출구에 들어간 쪽. features는 두 트랙 경로를 합쳐 횡단보도 진입을 본다. 이어 보지 않은 이벤트는 비움 |

## 3. signal — `outputs/signal/<video>.csv` (`traffic_light.color`)

한 행 = 신호 상태가 바뀐 구간 1개 (영상 전체의 빨간불 시간표).

| 컬럼 | 뜻 |
| --- | --- |
| `video` | 영상 |
| `t_start_s`, `t_end_s` | 구간 시작·끝 |
| `state` | `red` / `not_red` / `unknown` |

## 4. features — `outputs/features/<video>.csv` (`features.build`)

events의 컬럼 전부 + 아래 컬럼. MVP에서는 시계열을 요약값으로만 넣는다.

| 컬럼 | 단위 | 뜻 |
| --- | --- | --- |
| `entry_speed` | m/s | 진입 시점 속도 (참고값). 미터 좌표가 없으면 비움 |
| `peds_lost` | 명 | 경로상 각 횡단보도 진입 직전 `merge_gap_s` 안에, 그 횡단보도 경계에서 사람 박스 높이 × `occluded_edge_box`(픽셀)보다 안쪽에서 끊긴 보행자 트랙 수의 합 (1 이상이고 `peds_at_entry`가 0이면 가림 의심 → 제외) |
| `peds_at_entry` | 명 | 경로상 각 횡단보도(`crosswalk`=`exit`, `other_crosswalks_px`)에 차량이 진입한 순간 그 위에 있던 보행자 수의 합 (1 이상이면 미양보, 0이면 양보) |
| `no_yield_at` | - | 진입 순간 보행자가 있던 횡단보도 이름 (`exit` 또는 `other_crosswalks_px`의 이름, 여러 개면 `;`로 구분, 없으면 비움). `corner`는 횡단보도끼리 겹친 모퉁이 영역(기술서 11.1 "횡단보도 영역") |
| `signal_at_stopline` | - | 정지선 통과 시각의 신호 상태 (`red` / `not_red` / `unknown`) |
| `stop_level` | - | 2단계 정지 위치 (`strict` 엄격 구간에서 정지 / `minor` 보통 구간에서만 정지 / `none` 정지 없음). 정지 = 구간 안에서 차 앞 끝이 1초 동안 max(`stop_move_min_px`, 박스 높이 × `stop_move_ratio`) 이하 이동(기술서 2.3). 판정할 수 없으면 비우고 사유를 `stop_note`에 적음 |
| `stop_note` | - | `stop_level`이 빈 이유: `stopline_hidden`(`t_stopline_s`가 없음, 구간에서 검출이 빠짐), `zone_unseen`(앞 끝이 처음 잡힐 때 이미 정지 구간 안이고 정지도 없음). 판정했으면 비움 |

## 5. judged — `outputs/judged/<video>.csv` (`rules.rule`)

features의 컬럼 전부 + 이벤트 로그 필드(기술서 3.3).

| 컬럼 | 뜻 |
| --- | --- |
| `intersection` | 교차로 이름 (`configs/site_*.yaml`의 `site`, 대시보드 필터 기준) |
| `wall_time`, `slot` | 실제 시각, 시간대(1시간, 예: 08–09시). 영상 파일 이름의 촬영 시작 시각 기준 |
| `vehicle_type` | 차·버스·트럭·오토바이 |
| `ped_result` | `yield` / `no_yield` / `exclude` (+ 제외 사유 `ped_exclude_reason`: `occluded` 가림 의심, `not_right_turn` 우회전 아님(사람 확인 때만), `camera_moved` 카메라가 움직인 구간) |
| `red_result` | `stopped`(준수) / `stopped_minor`(경미) / `not_stopped` / `exclude` / `na` (적색 아님 = 녹색·황색) (+ 제외 사유 `red_exclude_reason`: `signal_unknown` 신호 불명, `stopline_hidden` 정지선 가려짐, `zone_unseen` 정지 구간 진입을 못 봄, `rturn_signal` 우회전 전용 신호, `camera_moved` 카메라가 움직인 구간). 모드는 집계 때만 적용: 보통 모드는 `not_stopped`만, 엄격 모드는 `not_stopped`·`stopped_minor`를 위반 의심으로 셈 |
| `status` | `auto` (규칙 판정 그대로). 사람이 확인한 이벤트는 labels에 행이 생기고 `eval.report`가 합쳐 `reviewed`로 센다 |
| `clip` | 위반 의심 클립 경로 (`eval.clips`가 채움, 없으면 비움) |

## 6. labels — `data/labels/` (사람이 단 정답)

자세한 규칙은 `docs/labeling_guide.md`.

| 파일 | 컬럼 |
| --- | --- |
| `<video>_<라벨러>.csv` (이벤트 라벨) | `video`, `event_id`, `cls`, `t_enter_s`, `ped_label`, `red_label`, `labeler`, `note` |
| `<video>_red.csv` (빨간불 시각) | `video`, `t_start_s`, `t_end_s`, `labeler` |

- `ped_label`: `yield` / `no_yield` / `exclude`. `red_label`: `stopped` / `stopped_minor` / `not_stopped` / `exclude` / `na`.
