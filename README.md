# Nero: SpaceMouse teleop · IMU leveling · camera-aligned pick & place

## Nero stand-alone (no nero-control repo) — 2026-11-24

이 PC에는 `nero-control` 레포가 없어서, `--arm nero` 경로는 pyAgxArm의 Nero MDH
기구학(`arm_models.MdhModel("nero")`, 컨트롤러의 `fk()`/`get_flange_pose()`와 동일한
플랜지 프레임)과 pyAgxArm Nero 드라이버(`arm_models.connect_nero`)로 바로 돕니다.
`src/orientation_constrained_nero_ctrl/`를 나중에 넣으면 예전 URDF 경로가 자동으로 다시 쓰입니다.
venv는 `~/venv` (`.venv` 심볼릭 링크).

```bash
source ~/venv/bin/activate
python tools/nero_check.py                 # 읽기만: 펌웨어 · 모드 · 관절각 · 플랜지 좌표 · enable 상태
python tools/nero_check.py --watch         # 5 Hz 갱신 (손으로 팔을 움직이며 관절각 확인)
python tests/test_nero_offline.py          # 하드웨어 없이 전체 스택 검증 ("all nero checks passed")
python src/teleop/spacemouse_teleop.py --arm nero --calib               # 퍽 축 확인 (팔 안 움직임)
python src/teleop/spacemouse_teleop.py --arm nero --dry-run             # 실제 퍽, 가짜 팔
python src/teleop/spacemouse_teleop.py --arm nero --can can0 --free --liquid --speed 30   # ★ 첫 실주행
python src/teleop/spacemouse_teleop.py --arm nero --can can0 --free --liquid --speed 30 --calib-mouse   # 퍽 방향 다시 맞추기
python src/teleop/spacemouse_teleop.py --arm nero --can can0 --v-lin 0.05 --v-ang 0.3 --up 0 0 1   # 탁상 설치일 때
```

처음 연결 시 확인된 것: 펌웨어 1.12 (`--fw auto` → pyAgxArm v112 프로파일), CAN 1 Mbps `can0`,
컨트롤러 모드가 **LINKAGE_TEACHING_INPUT**(리더-팔로워 입력 모드)였음 — `connect_nero`가
`set_normal_mode()`로 일반 CAN 제어 모드로 바꾼 뒤 enable 합니다. 리더(LEADER) 팔은 제어하지 마세요.

**퍽 방향 캘리브레이션(첫 실행 자동)**: 팔에 접속하면 `src/data/nero_setup.json`에 퍽 매핑이 저장돼
있지 않은 경우 MOUSE MAP 위저드가 먼저 돕니다. 팔이 TCP 축 하나를 따라 1.5 cm 갔다가 돌아오면,
**툴이 간 방향으로 퍽을 0.5 초쯤 밀어 주세요** — 3축 반복. 회전(트위스트)도 같은 매핑을 따릅니다.
잘못 밀면(det = -1 / 같은 축 두 번) 2 초 뒤 자동 재시도(최대 3회). 이후엔 저장된 매핑을 쓰고,
다시 맞추려면 `--calib-mouse` 또는 실행 중 `m`. 건너뛰려면 `--no-calib-mouse`.

**IMU 역할**: `tools/start.sh` 기본은 `--imu auto --imu-checkpoint`(2026-12-06부터, 아래 체크포인트 모드). `--imu-loop` 를 주면 LOCK 에서 IMU 실시간 수평 보정이 **켜져** 있습니다
(끄면 자세별 처짐으로 EE 각도가 1~3° 틀어짐). 단 픽앤플레이스 구간에서는 자동으로 **HELD**(멈춤): 스테이션 복귀·태그 정렬(hover 15 mm 위에서
위치 잡기 — 카메라 보정만 동작) → `d` 하강 → `g` → `u` 상승까지 IMU 는 손대지 않고, `u` 로 올라오거나 퍽으로 hover 에서 4 cm 넘게 벗어나면
다시 켜집니다(로그 `IMU leveling HELD / resumed`). `--no-imu-loop` 는 모니터·캘리브레이션만, `--imu-checkpoint` 는 체크포인트 방식(기본).

**자동 수평 보정(IMU LOCK) 테스트 순서** — IMU는 `--imu auto`로 찾음 (현재 `/dev/ttyUSB1`, 200 Hz)
```bash
python src/teleop/spacemouse_teleop.py --arm nero --can can0 --imu auto --free --liquid --speed 40
#  i  : 툴(또는 그리퍼로 잡은 평판)을 테이블에 **완전히 평평하게 댄 상태**에서 누름.
#       → IMU '수평' 기준 저장 + FK로 세계 수직(up)을 직접 측정해 base 축에 스냅·저장 ("up := base +z" 로그)
#  k  : IMU MOUNT 위저드 — 팔이 두 툴 축으로 ±8° 기울고 돌아옴(4회, ~15 s) → R_tool_imu.
#       i 를 먼저 했으면 LOCK의 수평 축을 IMU 측정값으로 바꿈 ("LOCK level axis := IMU-measured …")
#  l  : LOCK — 툴이 IMU가 정의한 수평으로 들어가고, 폐루프가 잔류 기울기(처짐)를 지움. HUD 'imu tilt=' → 0
#  e  : 에피소드 기록 시작/정지 (imu_tilt_deg 포함) → 종료 후 리포트
python tools/level_report.py            # LOCK 구간 tilt 평균/p95/최대, IMU 보정량, 외란 후 복귀 시간
```
HUD는 FREE에서도 `imu tilt=…° (ref set; LOCK to correct)` 로 현재 기울기를 보여줍니다. 보정이 안 된 상태면
`NOT calibrated: i flat on table, then k`. `i`에서 "puck-up axis is N° away from any base axis" 경고가
나오면 댄 면이 툴 축에 수직이 아니거나 팔이 기울어 설치된 것 — 그 경우 로그에 찍힌 `--up x y z` 로 시작.

테스트 아이디어: LOCK 상태에서 (1) 가만히 두고 tilt가 0.1° 이하로 수렴하는지, (2) 퍽으로 10–20 cm 이동·요 회전
후에도 유지되는지, (3) 툴을 손가락으로 살짝 눌러 1–2° 기울였다 놓고 1–2 초 안에 복귀하는지, (4) 그리퍼에 무게를
달아 처짐이 생겨도 보정되는지(`corr` 가 커짐, 6° 상한). 보정은 팔이 거의 정지해 있을 때만 적분됩니다.

**태그 인식 · 스테이션 복귀 테스트** (D405 + AprilTag 36h11; 태그 크기는 `src/data/nero_setup.json`의 `tag_size_m`, 기본 30 mm)
```bash
python tools/tag_check.py --view                     # 팔 없이 영상 창으로 태그 확인 (--tag-size 로 인쇄 크기 지정)
python tools/tag_check.py --tag-size 0.03            # 팔 없이: 태그 id · 위치[mm] · 거리 · 재투영오차 · 지터 (10–25 cm 에서)
bash tools/start.sh --camera --view                  # 텔레옵 + 카메라 + 실시간 영상 창(태그 외곽선·id·거리·마지막 스테이션까지 오차)
#  c : 카메라 외부파라미터 위저드 (태그가 보이는 상태, 팔이 ±2 cm/±6° 움직임) — 첫 1회 필수. 기본값은 추측이라 정렬이 엉뚱한 방향으로 갈 수 있음
#  v : 지금 보이는 태그 + 마지막 스테이션까지의 보정량
#  t : 스테이션 저장 (자세 + 그 순간 보이는 태그 전부; 가장 가까운 태그가 기본) → st_01, st_02 …
#  b : 마지막 스테이션으로 복귀 / 1~9 : st_01~st_09 로 복귀 / 0 : 저장된 스테이션과 태그 목록
#      복귀 = 가르친 hover 자세로 관절 이동 → 보이는 태그(저장된 것 중 아무거나)로 정렬. --pre-back / --pre-up [m] 을 주면 그만큼 뒤+위의 "사전 자세"를 먼저 거침(기본 0)
#      → 태그가 몇 cm 옮겨져도 화각 안에 들어오고, 옛 자리로 돌진하지 않음. 거리는 --pre-back / --pre-up [m] 으로 조절
python tools/station_repeat_test.py --teach --trials 5             # 현재 자세를 스테이션으로 저장하고 5회 반복 테스트
python tools/station_repeat_test.py --station st_01 --trials 10 --offset-mm 50 --offset-deg 8
python tools/station_repeat_test.py --station st_01 --no-align     # 카메라 보정 없이 관절 재생만의 재현 오차
python tools/station_repeat_test.py --calib-cam --teach            # 카메라 위저드부터 (태그 보이게 두고)
```
카메라를 다른 방향으로 다시 달았을 때(예: 배선 때문에 180° 뒤집기): 코드는 카메라 방향을 `T_tool_cam` 으로만 알므로
태그 보이는 곳에서 `c` 를 한 번 다시 돌리면 됩니다. 이전 값은 `T_tool_cam_prev` 로 남고, 옛 방향으로 저장한 스테이션은
`python tools/migrate_stations.py` 로 스냅샷을 새 카메라 기준으로 변환(백업 자동)하거나 `t` 로 다시 저장하세요.

복귀 메커니즘: ① 가르친 hover(또는 `--pre-back/--pre-up` 사전 자세, 기본 0)로 관절 이동 → ② 카메라가 본 태그와 저장
스냅샷의 차이로 TCP를 반복 보정(최대 12회, 이득 0.7, 매 회 0.35 s 정착). `--pre-back 0.05 --pre-up 0.05` 를 주면 예전처럼
뒤·위 사전 자세를 먼저 거칩니다. `--view` 는 반복 테스트에도 됩니다.

반복 테스트 1회: 스테이션에서 무작위 ±30 mm/±5° 벗어남 → 관절 재생으로 복귀 → **복귀 직후 카메라가 본 오차**(팔 혼자의 재현
정밀도) → 정렬 → **정렬 후 잔차**, 반복 횟수, TCP 보정량. 요약(평균/최대)과 JSON 리포트(`src/data/reports/`)가 남습니다.
`--dry-run --teach --trials 3` 으로 하드웨어 없이 흐름을 볼 수 있습니다.

**태그 크기** — "태그 크기"는 **검은 사각형 변**(8모듈)이고 흰 여백은 포함하지 않습니다(흰 1모듈 기준 ×8/10).
기본 설정은 검은 변 15 mm 소형, 흰 여백 포함 30×30(검은 변 24 mm), 40×40(검은 변 32 mm) 세 종류를 **자동 구분**합니다: D405 스테레오 거리와
PnP 거리의 비율로 실제 크기를 알아내 ID별로 기억합니다(`tag_size_candidates_m: [0.015, 0.024, 0.032]`). ID를 직접 지정하면 그게 우선.
```bash
python tools/tag_check.py --view                              # 로그의 "auto from depth among [24, 32] mm (id 3≈24, id 9≈32)" 로 확인
python tools/tag_check.py --view --tag-overall-candidates 30,40,50 --save-tag-sizes   # 후보 변경·저장
python tools/tag_check.py --view --tag-overall 12:30.2 --save-tag-sizes               # 특정 ID 고정
```
스테이션 저장 시 그때 식별된 크기가 함께 저장되고, 설정과 다르면 로드 때 경고합니다. 태그가 영상에서 60 px 미만이면 자세 추정이
흔들리니 `v` 출력의 px 를 확인하세요(1280×720, 20 cm 거리에서 24 mm ≈ 78 px, 32 mm ≈ 104 px).

**픽앤플레이스 티칭 — 시연으로 가르치기 (`h` 픽, `w` 중간점, `j` 플레이스)** — 스테이션 이름은 태그 번호 (`pick_7`, `place_8`)
```bash
bash tools/start.sh --camera --view --xl430
#  ① 집는 자세(그리퍼 열린 채)에서 h : 15 mm 상승(--hover-mm) → 태그 → pick_7 저장(집는 자세는 approach) → 드라이브 녹화 시작
#  ② 편한 중간 지점까지 이동 → w : pick_7 → mid 경로 저장, 녹화 중지
#  ③ 랙에 딱 들어가는 자세까지 조심히 이동 → j : 15 mm 상승(--hover-mm, h 와 같음) → 태그 → place_8 저장 → 녹화 시작
#  ④ 아까 중간 지점 근처로 되돌아가 → w : place_8 → mid 저장 + 자동으로 pick_7→mid + 역순(mid→place_8) 을 이어 붙여
#     path_pick_7_to_place_8 생성(두 중간점 차이는 브릿지로 잇고 재생 때 스무딩) + 레시피 pick_7_place_8.json
#  재생: 7 → d → g → u → 8 (이어 붙인 경로를 다듬어 재생 → 태그 정렬) → d → g → u → 7 (같은 경로를 거꾸로 재생해서 복귀)
#   텔레옵을 막 다시 켠 뒤(직전 스테이션 모름)엔 팔이 녹화 경로 위(관절 노름 0.25 rad 이내)에 있으면 그 경로의 출발 스테이션으로 보고 경로대로 감;
#   멀면 예전처럼 hover로 바로 감(로그에 이유 출력). 그리퍼 g 는 0.5 s 안에 반복 입력되면 무시, 밀린 열기/닫기는 마지막 것만 실행.
#  위치만 다시 잡기 H (패널 '위치만 다시 잡기'): 잡는/놓는 자세에서 H → 10 mm 들어 태그를 읽고, 그 태그의 기존 pick_N/place_N
#   (둘 다 있으면 지금 스테이션/결합 규칙)의 hover·태그 스냅샷·approach 만 새로 저장. 녹화 경로·중간점·레시피는 그대로, 새 녹화도 안 시작함.
#   경로 재생은 예전 hover 관절에서 끝나고 바로 새 태그 기준으로 정렬하므로 위치가 조금 바뀐 건 정렬이 메움.
#  플레이스만 다시 가르칠 때(재시작 뒤 h 없이): 픽 태그 키로 그 픽에 먼저 간 다음 j → 중간점 근처 w. 그 픽의 pick→mid 경로와 이어 붙임
#   (픽에 안 들렀으면 가장 최근에 저장된 pick→mid 와 이어 붙이고 로그에 이름을 찍음).
#  경로 재생은 팔에 가장 가까운 경로점부터 시작하되, 지금 레일 위치에서 녹화된 구간에서만 찾음
#   (레일 다른 칸의 비슷한 자세로 건너뛰지 않음).
#  (w 를 생략하고 h → 이동 → j 로 바로 가르치는 예전 방식도 그대로 됩니다)
python src/demo/run_demo.py --recipe src/data/recipes/pick_7_place_8.json --camera --xl430 --start-at pick_7 --step
```
- **카메라 보고 내려가기**: `h`/`j`를 누를 때 집는(끼운) 자세에서도 태그가 보이면 그 스냅샷을 함께 저장합니다. 재생의 `d`는
  5 mm씩 내려가며 매 단계 태그를 보고 삽입 축에 수직인 오차와 회전을 보정하고, 마지막엔 끼운 자세 스냅샷에 0.5 mm/0.15°까지
  정렬합니다(로그: `N guided steps, blind 0 mm, final 0.3 mm`). 끼운 자세에서 태그가 안 보이면 예전처럼 맹목 하강.
  측면 오차가 8 mm를 넘으면 멈춥니다(뭔가 잘못된 것).
- 재생은 기록을 그대로 틀지 않고 **다듬어서** 틉니다: 멈칫거림 제거 → 경로 모양을 정하는 경유점만 남김(TCP 기준 `--replay-tol-mm`,
  기본 15 mm 안의 흔들림은 무시) → 경유점을 지나는 스플라인 → 가감속 제한(`--replay-qdot` 2.0 rad/s, `--replay-qddot` 4.0 rad/s² — 사용자 요청으로 2배씩: 0.25 / 0.5 → 0.5 / 1.0(12-21) → 1.0 / 2.0 → 2.0 / 4.0(12-22)) — 가감속은 S자(`--replay-ease` 0.8 s, 2026-12-22 사용자: 타다닥 → 0.3, 아직 요동 → 0.8 — 가속도가 갑자기 바뀌지 않고 서서히, 굽은 곳마다 느려졌다 빨라지는 출렁임이 녹화 경로 11개에서 36 → 20번, 전체 시간 +8 %, 굽은 곳을 최대 10 mm 안쪽으로 질러감(넘으면 절반으로); `0.3` = 직전, `0` = 예전 사다리꼴)의
  사다리꼴 속도. 로그에 경유점 수·소요 시간·내 경로에서 최대 벗어난 거리가 찍힙니다. 원본 그대로 빠르게 틀려면 `--replay-raw`.
- **랙에서 빼고 넣는 양 끝은 천천히, 운전한 그대로**(2026-12-18): 재생 경로의 처음·끝 50 mm(스테이션에서의 TCP 직선거리)는 다듬지 않고 녹화한 길을 TCP 30 mm/s 이하로 틉니다(로그 `leaving slowly` / `entering slowly`; 2026-12-22에 15 → 30, 가속도도 같은 비율로 — 되돌리기 `--replay-slow-speed 15`). 예전엔 이 구간도 다듬어져 pick_30 뽑기가 최고 57 mm/s, 40 mm 다 빠지기 전에 옆으로 틀었음. 조정 `--replay-slow-mm 50 --replay-slow-speed 15`(패널 추가 인자, `run_demo` 동일), `--replay-slow-mm 0` = 예전 동작. 이 구간은 관절도 약 4°/s 이하, 녹화 샘플은 살짝 다듬어(1 mm 이내) 손목이 떨지 않게(2026-12-18 손목 22°/s·툭툭 끊김 수정). 팔이 경로 시작에서 관절로 60° 넘게 떨어져 있으면 휘두르지 않고 `NOT replaying`. 드리프트 맞춤(fit)은 랙 구간(끝 50 mm) 안에서는 통째로 평행이동, 그 밖 50 mm에서 페이드(예전엔 랙 안에서 페이드해 비스듬해짐). 경로 끝에서 녹화가 스테이션 위로 곧게 내려온 부분(옆 6 mm 안, 15 mm 이상)은 그 위 꼭짓점까지만 재생하고 스테이션 hover까지 정확한 수직 직선으로 내려감(로그 `entry: ... straight down`, 끄려면 `--no-vertical-entry`; 24웰 랙에 사선으로 들어가 부딪혔음). 이 느린 구간에서는 IMU 레벨링도 그때까지의 보정을 유지만 하고 새로 쌓지 않음(레벨러는 느릴 때만 보정해서 랙 앞에서 손목을 까딱였음). 이동 중 IMU를 아예 끄려면 `--no-transit-level`.

**경로만 녹화 `R` (2026-12-19).** 스테이션을 다시 저장하지 않고 두 스테이션 사이 경로만 녹화: 출발 스테이션 hover에서(숫자 키로 가서) `R` → 퍽으로 운전(레일은 x1~4) → 도착 스테이션 hover 근처(40 mm 안, 같은 레일 센서)에서 다시 `R` → `path_<출발>_to_<도착>` 저장, 예전 파일은 `.bak`. `h`/`j`는 스테이션 자세를 다시 저장하고 녹화 중이던 경로도 덮어쓰니 경로만 추가할 땐 `R`. 패널 버튼 "경로만 녹화".

**디스크 픽 진입 높이 (2026-12-20).** 녹화 경로로 디스크 픽(`--entry-clear pick_29:30`)에 들어갈 때, 경로가 바닥(잡는 위치)에서 30 mm 아래로 내려가기 직전에 경로를 떠나 그 높이로 픽 바로 위까지 옆으로 간 다음 수직으로 내려감(hover 위치는 그대로). 끄기 `--entry-clear ''`.

**디스크 안쪽 잡기 (2026-12-20).** 사이클에서 디스크 픽(`--inner-grip pick_29`)은 팁박스 플레이스에서 디스크 픽으로 가는 동안(출발 3초 뒤부터, `--inner-close-delay`) 그리퍼를 완전히 닫고, `d` 뒤 10 mm 벌려(`--cycle-inner-mm`) 뚜껑 안쪽을 잡음. 디스크 플레이스에서는 10 mm 닫아 놓고, 다음 팁박스 픽으로 가는 동안 원래 간격으로 돌아감. 사이클 잡기 출력은 12 %(`--cycle-grip-pct`, 예전 7 %는 너무 느림; `g`는 7 % 그대로).

**디스크 플레이스 hover 30 mm (2026-12-20).** `--hover-at place_26:30`(기본): `26` → `d`(놓는 자리) → `H`(퍽으로 직접 가도 됨) 하면 그 자리에서 30 mm 올라가 태그를 읽고 hover로 다시 저장(다른 스테이션은 `--hover-mm` 그대로). 경로·레시피는 안 바뀜. 끄기 `--hover-at ''`.

**시연 화면 (2026-12-19).** 패널 서버(`tools/gui_pc.py`)를 켠 채 http://127.0.0.1:8765/demo — RGB · 뎁스(왼쪽 위·아래)와 3D 시뮬레이션(오른쪽)이 화면 대부분, 화면 글자는 영어, 위 띠에 상태·사이클 순서와 ▶ 사이클 시작 / 이번 것 끝나고 멈춤 / 레일 정지 / 비상정지(Esc)만. 사이클은 토글로 둘 중 하나 선택(1 = 96웰+24웰 `pick_30>place_2, pick_25>place_1`, 2 = 팁박스+디스크 `pick_31>place_27, pick_29>place_26`, 일반 패널과 선택 공유), 반복 횟수는 일반 패널 값. 텔레옵·비전·레일 시작은 일반 패널에서. 녹화 버튼은 3D 칸 오른쪽 아래.

**픽앤플레이스 사이클 (2026-12-18).** 패널 "사이클"에서 토글로 둘 중 하나 고르고(1 = 96웰+24웰, 2 = 팁박스+디스크; 바꾸려면 panel.html `CYCLES`) 반복 횟수 정한 뒤 ▶. 쌍마다 픽 이동·정렬 → `d` → 잡기 → `u` → 플레이스 이동·정렬 → `d` → 놓기 → `u`. 픽 전에 그리퍼가 닫혀 있으면 먼저 엶. 멈추는 경우: 도착 후 태그가 2.5 mm / 1.5° 넘게 어긋남·안 보임, `d`/`u` 실패(`d` 마지막 정렬은 1.5 mm / 1.5° 안이면 통과), 비상정지. 팔은 그 자리에 둠. "이번 것 끝나고 멈춤"은 지금 쌍의 플레이스까지 하고 멈춤. 터미널은 `--cycle '...' [--cycle-repeat N]` + 키 `C`. 사이클의 놓기는 완전히 열지 않고 잡은 간격에서 +10 mm만 벌림(`--cycle-release-mm`, 그리퍼 mm 캘리브레이션 필요), 다음 픽도 그 간격에서 잡음 — 다른 열기 동작 없음. 사이클의 잡기는 지금 간격에서 최대 10 mm만 닫고(`--cycle-grip-mm`, 출력은 `g`와 같음) 잡힌 게 없어도 계속 진행(물체 없이 돌리기; 잡힘 판정이 틀리기도 함). 물체 없이 반복해도 간격 그대로(10 mm 닫고 10 mm 벌림). 그리퍼 명령 실패(통신, 한 번 재시도 후)면 올리지 않고 멈춤. 사이클의 `u`는 hover까지 올리기만 하고 태그 재정렬은 안 함(바로 다음 스테이션으로 떠나니까; 손으로 누른 `u`는 재정렬함).
그리퍼 버튼은 열기 `o` / 잡기 `G` 따로(토글 `g`는 터미널에 남음 — 상태가 어긋나면 반대로 동작했음).
TIPBOX 플레이스(`place_27`)의 `u`는 월드 수직으로 30 mm만 올림, 태그 정렬 없음(나올 때 윗부분이 닿았음). `--lift-up place_27:30`(기본값, 쉼표로 여러 개, `''` = 끔).
스테이션 사이 경로가 녹화 안 돼 있으면(예: 96 플레이스 → 24 픽) 직행하지 않고 두 스테이션의 `→ mid` 경로를 이어 붙임: 출발 쪽 `A → mid` 그대로 + `B → mid` 거꾸로, 둘이 관절로 가장 가까운 곳(둘 다 스테이션에서 8 cm 넘게 떨어지고 같은 레일 센서)에서, 없으면 두 중간점에서 짧은 관절 이음(레일이 다르면 거기서 이동). 두 스테이션이 같은 레일 센서인데 반쪽 경로들이 다른 센서를 들렀다 오면(예: 96 플레이스 SW3 → 24 픽 SW3 이 SW4 왕복) 레일은 그대로 두고 팔만 녹화대로. 이음이 관절로 30° 넘게 벌어지면(다른 팔꿈치·다른 자리, 예: TIPBOX) 가지 않음 — 그 경로를 녹화해야 함. 마지막 스테이션에서 이미 퍽·레일로 벗어났으면(hover 60 mm 밖이거나 다른 레일 센서) 잇지 않고 예전처럼 가르친 hover로 바로 감 — 막힌 것 없는지 보고 누를 것.
- **경로 끝을 H 위치에 맞춤**(2026-12-18): 엔코더 드리프트로 며칠 지난 경로는 옛 관절값(바닥 쪽)에서 끝남 → 재생 때 끝 50 mm에 (H로 다시 잡은 스테이션 − 경로 끝) 관절 차이를 서서히 더해 정확히 스테이션에서 끝나게, 시작 50 mm는 지금 팔 위치에서 출발하게 맞춤(파일은 안 바꿈, 로그 `drive end fitted`). 5° 넘게 다르면 적용 안 함. 롤백 `--replay-no-fit`.
- **팔꿈치 모양이 녹화와 다르면 툴 경로로 재생**(2026-12-18, 재녹화 없이): 7축이라 같은 끝 위치를 다른 팔꿈치로 잡을 수 있음(어깨 j2≈0 근처에서 퍽 운전 중 팔꿈치가 가운데 쪽으로 흐르다 다른 갈래로 넘어감 → pick_31을 그 상태로 H). 예전엔 재생 시작에 관절 직선 이동으로 녹화 자세까지 휘둘렀음(35°, 랙 안에서 팁박스 들고 → 비상정지). 지금은 툴이 녹화 시작점 근처(30 mm)인데 관절이 5° 넘게 다르면 관절 대신 **녹화된 툴(TCP) 경로**를 지금 팔꿈치 그대로 IK로 따라감(로그 `following your recorded TOOL path`): 툴·잡은 물체는 녹화 길 그대로, 랙 안 50 mm는 팔꿈치 그대로 천천히, 랙 밖에서는 팔꿈치를 녹화 자세 쪽으로 끌어당김. 단 팔 몸통 모양은 녹화와 다를 수 있음(pick_31→place_27 시뮬: 중간은 같은 공간, place_27 근처는 팔꿈치 위치가 다름) — 처음 몇 번은 옆에서 보고 비상정지 준비.
- 집는 자세 바로 위에서 태그가 화각 밖이면 `--hover-back-mm 40` 으로 **뒤로도** 빠진 자세에서 읽게 하세요(상대 이동이 그대로
  되돌리니 정밀도는 같음). 태그 일부만 보이는 건 인식 불가(AprilTag 는 네 모서리+코드 전부 필요) — 작은 태그를 2~4개 붙이면
  재생 때 **아무거나 하나만 보여도** 정렬됩니다.
- 복귀(`b`/숫자)는 기본으로 가르친 hover 자세로 바로 가서 정렬합니다(경로 재생 뒤와 동일); 뒤·위로 빠진 pre-pose 를 거치려면 `--pre-back 0.05 --pre-up 0.05`. 픽과 플레이스는 **서로 다른 태그**를 쓰세요(같으면 경고). 한 태그에 `pick_N`·`place_N`이 둘 다 있으면 숫자 키는 지금 스테이션에서 녹화 경로가 있는 쪽 → 지금 있는 스테이션 → 픽 다음엔 플레이스/플레이스 다음엔 픽 순으로 고릅니다. 같은 태그로 다시 저장하면 덮어씁니다. 태그 번호가 10 이상이면 `0`으로 목록, `b`=최근.
- 스테이션 태그 정렬은 **6축**(위치 + roll/pitch/yaw, 2026-12-18): 관절 엔코더가 며칠 사이 조금씩 틀어져 저장 관절로 가면 태그가 1~1.5 cm·수 도 어긋나 보이는데, 예전 yaw만 맞추는 정렬은 기울기 1~2.5°를 남겨 잡는 위치가 몇 mm 틀어졌음. 회전 허용 0.5°(작은 태그의 roll/pitch는 yaw보다 흔들림). 경로·스테이션은 그대로 씀. **롤백**: 패널 추가 인자(또는 `start.sh`/`run_demo.py`)에 `--align-yaw-only` → 예전 동작. 로그 첫머리에 `station tag alignment: all 6 axes` / `translation + yaw only` 로 어느 쪽인지 찍힘. 시연 전엔 `H`로 위치를 다시 잡아 두면 가장 정확.
- `d` 하강·`u` 상승 속도(2026-12-22): 기본 20 mm/s(`--du-speed`, 예전 10). 가속도 상한도 같이 올려 시간이 실제로 절반(카메라 하강 5 mm 스텝 포함). 태그 정렬 보정·`h`/`H` hover 상승은 그대로. **되돌리기**: 추가 인자 `--du-speed 10`.
- 태그 정렬 보정 이동은 **부드럽게**(2026-12-18): 예전엔 보정 한 번의 시간이 거리에 비례해 줄어 마지막 0.5~1 mm 보정이 0.02~0.05 s짜리 툭 치기(2.6~5 m/s²)였고, 0.35 s 고정 대기 뒤 바로 측정해 떨리는 중에 찍힐 수 있었음. 지금은 보정마다 가속도 상한(0.05 m/s², 0.5 rad/s² → 1 mm ≈ 0.34 s, 0.5° ≈ 0.32 s)을 두고, 측정 관절이 멈춘 뒤(최대 1.5 s) 새 프레임으로 다시 봄. `d`의 하강 스텝(마지막 짧은 스텝 포함)과 태그 없는 `d`/`u` 이동도 같은 가속도 상한. 정렬이 1~2초 길어짐. **롤백**: 추가 인자 `--align-jerky`. 로그 첫머리 `smooth steps, look when still` / `speed-timed steps` 로 확인.
- 태그 정렬이 끝나면 **IMU 수평 보정을 고정**(HUD `IMU HELD`)하고 `d`/`g`/`u` 동안 자세를 그대로 유지합니다(지그에 닿아도 보정으로
  비틀지 않음). `u`로 올라오면 다시 풀립니다. 레시피 재생도 동일.
- 기록은 `h`/`j` 와 다음 `h`/`j` 사이의 조작만 담고, 마지막 하강 구간은 잘라 hover 자세로 끝나게 다듬습니다. 태그가 안 보여 저장에
  실패하면 기록도 버려지니 `--hover-mm` 을 키워 다시.

**IMU 수평 보정: 체크포인트 모드 (`--imu-checkpoint`, 기본)** — 운전 중 연속 루프 대신, 중요한 순간에만 한 번씩 수평을 맞추고 그 보정을 유지
```bash
bash tools/start.sh --camera --view --xl430 --imu-checkpoint   # 자동 레벨링 없음 — 키 L 로만. 스테이션 이동·정렬·d/g/u 는 카메라만 (2026-12-08)
# 키 L: 지금 자리에서 한 번 레벨링 (FREE 모드·루프 HELD 중에도 동작)
bash tools/start.sh ... --imu-loop                              # 기존 연속 루프(LOCK 중 정지 시마다 적분)
```
체크포인트: 팔이 선 상태로 IMU 적분기(gain 2/s)를 돌려 기울기가 0.15° 아래로 0.3 s 유지되면(최대 2.5 s) 보정을 목표 자세에
접어 넣고 멈춥니다. 로그 `[level] checkpoint at the hover of place_8: tilt 1.63° → 0.12° in 0.9 s, attitude corrected 1.5°`.
연속 루프는 스테이션 이동·태그 정렬·d/g/u 동안 원래 HELD 상태라서 실제로 수평이 필요한 hover 에서는 보정이 없었는데,
체크포인트 모드는 바로 그 지점을 채웁니다. **2026-12-08 사용자 결정 — IMU 는 이동 중에만, 스테이션에선 태그만:**
픽 버튼 → 태그 정렬(IMU 끔) → `d` 태그 보며 하강 → `u` 올린 뒤 태그로 hover 재정렬(IMU 끔) →
플레이스 버튼 → **녹화 경로 재생 중엔 IMU 수평 보정 켬**(기록된 관절 경로를 그 자세로 살짝 기울여 재생, TCP 위치·팔꿈치는 경로 그대로;
IMU 가 정지 상태일 때만 적분 — 느린 구간·레일 대기 중에 맞추고 빠를 땐 유지) → 도착하면 IMU 끄고 태그 정렬 → `d`/`u` 태그.
퍽으로 4 cm 넘게 움직이면(`--imu-loop`일 때) 실시간 루프가 다시 켜짐. 체크포인트 모드의 자동 레벨링(정렬 뒤·d 직전)은 없앰 — 키 L 만.

**스테이션 간 이동 충돌 회피 (`--transit-mm`, D405 깊이 가드)** — `b`/`1~9`/레시피 `return` 에 적용
1. 출발·도착 중 높은 쪽보다 `--transit-mm`(기본 150 mm) 위로 수직 상승 → 카메라가 진행 방향을 보도록 요(yaw) 회전 →
   수평 이동 → 요 복귀 → 사전자세로 하강 → 태그 정렬. (0 이면 예전처럼 관절 이동)
2. 깊이 가드: 출발 직전 D405 깊이로 **통로(반경 10 cm) 안 가장 높은 점**을 재서 그보다 6 cm 위로 비행 높이를 올리고,
   수평 이동 중 TCP 앞 10 cm 상자 안에 점이 잡히면 **즉시 정지**("transit BLOCKED"). 장애물을 치우고 키를 다시 누르면 재시도.
   `--no-depth-guard` 로 끔.
한계: 보는 건 D405(7–50 cm, 카메라 화각)뿐이라 "지금 보이는 것"만 반영되고, 보호 대상은 툴/그리퍼입니다. 팔꿈치·상완 충돌은
검사하지 않으며 재계획도 없습니다(멈추기만 함). 넓은 장애물이 있으면 `--transit-mm` 을 키우세요.

**팔꿈치(여유자유도) 조절 — `,` `.` / `n`**: Nero는 7축이라 같은 TCP 자세에서도 팔꿈치가 돌 수 있고, IK는 그 여유를
관절 중간값(팔꿈치가 펴진 쪽)으로 천천히(0.05 rad/s) 끌고 갑니다. 그래서 한번 올라간 팔꿈치가 잘 안 내려옵니다.
- `,` / `.` : TCP는 그대로 둔 채 팔꿈치를 한쪽/반대쪽으로 돌림 (키를 누르고 있으면 계속). 방향은 자세에 따라 다르니 둘 다 눌러보세요.
- `n` : 지금 관절 자세를 "선호 자세"로 저장 → 이후 여유 동작이 중간값 대신 이 자세로 수렴. `N` : 해제.
- `--ns-rate 0.1` 로 수렴 속도, `--elbow-joint` 로 돌릴 관절(기본 3) 변경.

**XL430 그리퍼 (OpenRB-150, `src/xl430_gripper.py`)** — 현재 `/dev/ttyACM1`, ID 12, 1 Mbps
```bash
python src/xl430_gripper.py scan --port /dev/ttyACM1     # 모터 찾기 (아두이노 시리얼 모니터가 ttyACM0 을 잡고 있어도 됨)
python src/xl430_gripper.py home                         # 전원 켠 뒤 1회 호밍 (텔레옵이 시작할 때 자동으로도 함)
python src/xl430_gripper.py setcal --open-mm 60          # 캘리퍼로 잰 완전 열림 간격 → mm 명령·[ ] 조그 가능
bash tools/start.sh --camera --view --xl430              # 텔레옵에 그리퍼 합치기 (--xl430 /dev/ttyACM1 로 포트 지정 가능)
#  g : 열기 ↔ 파지(--xl430-object-mm 로 물체 폭, --xl430-force 로 출력 %; 물체 폭 없이 닫을 때 기본 7 %)   [ / ] : 간격 -5 / +5 mm
#  HUD: "gripper gap 31.2 mm  load +3%  GRASPED"

**레일 (아두이노 Uno, 포토센서 4개, SW4 추가 2026-12-08)** — 아두이노 IDE 시리얼 모니터는 닫아 두세요(포트 독점).
```bash
python tools/rail.py status          # 센서 4개 상태 / 위치 / 정지 여부
python tools/rail.py sw2             # 센서 2까지 이동 (sw1 = 위 끝, sw4 = 아래 끝)
python tools/rail.py u 10            # 위로 10 초   (d 10 = 아래로 10 초)
python tools/rail.py u sw2           # 센서 2 까지 위로 (d sw2 = 아래로)
python tools/rail.py stop            # 정지
python tools/rail.py                 # 대화형: 포트를 계속 잡아 두어 명령마다 Uno 가 리셋되지 않음
```
포트는 `/dev/serial/by-id/usb-Arduino*`(데스크톱은 보통 `/dev/ttyACM0`, Jetson에선 그리퍼가 ACM0이라 `ttyACM1`), 9600 baud, 줄 단위 명령. 포트를 열면 Uno 가 리셋되어 2 초쯤 배너를 찍습니다.
리셋 직후 **첫 이동 명령은 `Unknown. u,<sec> / d,<sec> / s`로 거부되고 레일이 안 움직입니다**(시리얼 모니터에서도 같음) — 그래서 프로그램은 포트를 열면 `s`를 먼저 한 번 보냅니다. 센서 이동은 방향을 붙여서(`u,sw1`, `d,sw2`). SW1→SW2 약 35 s, 펌웨어 자체 상한 60 s.

**텔레옵·레시피에서 레일** — Uno가 데스크톱에 꽂혀 있으면 데스크톱에서 중계, Jetson에 꽂혀 있으면 `--rail-port auto`:
```bash
# 데스크톱 (시리얼 모니터 닫고):  ~/venv/bin/python tools/rail_pc.py --jetson 192.168.50.2:5811
# Jetson:  bash tools/start.sh ... --rail-listen 192.168.50.2:5811 [--rail-peer 192.168.50.1]   (peer 기본 = --vision-peer)
#  x 다음 1 / 2 / 3 / 4 (3 s 안에) : 레일을 SW1(위 끝) / SW2 / SW3 / SW4(아래 끝)로 — 팔은 그동안 계속 조작 가능.   s (또는 X) : 레일 정지 (resync 는 S)
#  t / h / j 로 저장하는 스테이션에 그 순간 레일 위치("rail": "SW2")가 같이 저장됨 (이동 중·위치 모름이면 경고 후 없이 저장)
#  센서 사이 정지: x 로 이동 중 s 를 누르면 그 자리를 "출발 센서에서 몇 초"로 기억함 (예 "SW1 d12.30:SW2" = SW1에서 d로 12.3 s,
#   HUD "rail SW1~SW2"). 엔코더가 없어 시간으로 재는 것 — 다시 갈 땐 출발 센서로 간 뒤 같은 시간만큼 시간 이동(d,12.30).
#   그 자리에서도 x1~x4 방향은 앎(SW1~SW2 사이 → x1 은 u, x2·x3·x4 는 d). 스테이션도 이 자리로 저장 가능.
#  팔이 레일 위에 있음: 경로 녹화 중(h/j 다음 ~ w/j) 누른 x 는 경로에 "그 지점"으로 기록됨.
#   재생: 그 지점까지 팔 → 레일 출발 → 레일이 움직이던 동안의 팔 동작을 재생 속도 상한으로(2026-12-22부터, 먼저 끝나면
#   레일 도착 대기 — 레일 속도 자체는 펌웨어라 그대로; 그 구간 팔 동작을 티칭 시간에 맞춰 늘리기 = `--rail-arm-paced`(느리게 느껴져 기본 끔);
#   예전처럼 티칭 속도 그대로 = `--rail-arm-taught`) → 레일 도착 대기 → 나머지.
#   역방향 재생은 레일도 거꾸로(원래 센서로), 중간부터 시작하면 이미 지난 레일 이동은 팔이 움직이기 전에 먼저 끝냄.
#   기록된 경로가 없는 복귀 / 녹화 밖에서 옮긴 레일: 레일을 먼저 스테이션 센서로(팔 정지) → 그다음 팔.
#   녹화 중 s 로 센서 사이에 세우면 그것도 기록됨: 재생 때 같은 샘플에서 같은 시간만큼 이동하고 멈춤.
#   역방향 재생에서 그 자리로 돌아갈 땐 "그 자리→다음 센서"에 걸린 시간을 반대 방향으로 씀(위·아래 속도가 다르면 오차).
#   녹화 중 레일 이동이 실패하면(링크 끊김·시간 초과) 그 경로는 재생 거부 → 다시 티칭. w 와 j 사이(녹화 안 됨)엔 레일을 옮기지 말 것.
#  HUD: "rail SW2" / "rail → SW4 12s" / "RAIL DOWN: 이유".  q 로 끝내거나 링크가 끊기면 레일 정지(PC가 s 전송)
# 레시피 스텝: {"rail": "sw2"} (도착까지 대기, timeout 75 s) / {"rail": "d,3"} (시간 이동, 위치는 '모름'이 됨)
#             "return" 스텝은 경로에 기록된 레일 이동을 그대로 재생(위와 같음).  run_demo.py 에도 --rail-listen / --rail-port
```
위치를 모르면(전원 직후 센서 사이, 직접 보낸 시간 이동 후) `x2`·`x3`는 거부 — `x1`(위 끝)이나 `x4`(아래 끝)부터. 레일 링크는 비전과 별도 포트(5811)라 한쪽이 죽어도 다른 쪽은 산다.
python src/demo/run_demo.py --recipe ... --xl430          # 레시피의 gripper open/close 스텝도 XL430 으로
```
그리퍼 명령은 별도 스레드에서 돌아 팔 스트리밍(100 Hz)을 막지 않습니다. 캘리브레이션 파일은 `src/gripper_cal.json`.

주의
* **`up` (세계 수직) 방향**: 설정 기본값은 `[1,0,0]`(옆으로 눕혀 설치한 Nero, base +X가 위).
  탁상에 세워 설치했으면 `--up 0 0 1` 을 쓰거나 `src/data/nero_setup.json`의 `"up"`을 고치세요.
  틀려도 시작 시 10° 이상 기울어져 있으면 자동으로 FREE 모드로 시작하지만, `l`로 LOCK에
  들어가는 순간 "수평"으로 돌아가므로 처음엔 `--free`로 FREE 모드에서만 움직여 보세요.
* 퍽 축 매핑도 URDF 프레임 기준 기본값이라 MDH 플랜지 프레임에선 다를 수 있음 → `m` 위저드로 1회 교정.
* joint 6 가동범위가 -42°…+50° 로 좁습니다. 한계 근처(`nero_check.py`가 경고)에서 시작하면 IK 거절이 잦으니 손으로 중간쯤 옮기고 시작.
* 그리퍼 `--gripper`, 웨이포인트 `p` 는 nero-control 없이도 동작(pyAgxArm AgxGripper / plain JSON).

Drop `src/teleop/`, `src/demo/`, `src/data/recipes/`, `tests/` and `tools/` into
`nero-control/`. Everything talks to the arm directly through pyAgxArm and
streams `move_j` at 100 Hz — no ROS / MoveIt / mock ros2_control. **Nothing in
the code needs editing**: every hardware-specific number lives in
`src/data/nero_setup.json` and is written by in-program wizards.

```
src/teleop/nero_stream.py        NeroStreamer: TCP target → IK → guards → move_j stream;
                                 move_line / move_tool / goto_joints / hold; FakeRobot (with backlash)
src/teleop/arm_models.py         kinematics: Nero (URDF when nero-control is present, else MDH = pyAgxArm's fk) + DLS IK
src/teleop/wt901c.py             WT901C reader thread, register config, ImuLevel, LevelController, FakeIMU
src/teleop/calib_wizards.py      mouse map · camera extrinsic · IMU mount · IMU level reference
src/teleop/setup_store.py        the one JSON (nero_setup.json)
src/teleop/sim_bridge.py         UdpRobot: same stack drives Isaac Sim (--sim)
src/teleop/spacemouse_teleop.py  the teleop (LOCK/FREE, tool-frame puck, IMU lock, stations, recording)
src/demo/vision_d405.py          D405 + AprilTag 36h11 → T_cam_tag; FakeCamera
src/demo/stations.py             taught station = pose + tag snapshot + approach
src/demo/visual_align.py         teach-by-showing alignment (camera-frame goal)
src/demo/grid.py                 rack grid: teach 3 nests (origin, next column, next row) → all 24
src/demo/run_demo.py             recipe runner: goto → align → approach → gripper → retreat
tools/wt901c_check.py            your check script + --set-rate/--set-baud/--set-bandwidth/--vertical/…
tools/make_tags.py               print sheet of AprilTags with a 100 mm scale bar
tools/make_tag_stl.py            two-colour 3D-printable tags (white/black STL pairs, print face down)
tools/isaac_nero_bridge.py       Isaac Sim side of --sim
tests/                           offline checks (fake arm with backlash, fake IMU/camera, rendered tag)
```

## Install

```bash
sudo apt install libhidapi-dev
./.venv/bin/pip install "pyspacemouse>=2" pyserial opencv-contrib-python pyrealsense2 pillow
echo 'KERNEL=="hidraw*", SUBSYSTEM=="hidraw", MODE="0664", GROUP="plugdev"' | sudo tee /etc/udev/rules.d/99-hidraw-permissions.rules
sudo usermod -aG plugdev,dialout $USER     # re-login
python3 tests/test_teleop_offline.py && python3 tests/test_demo_offline.py
```

## 1. IMU: rate and mounting

```bash
python tools/wt901c_check.py -p /dev/ttyUSB0 --set-baud 115200          # if it was 9600; reconnect with -b 115200
python tools/wt901c_check.py -p /dev/ttyUSB0 -b 115200 --set-rate 200 --set-bandwidth 98 \
                             --outputs accel gyro angle --six-axis --vertical
python tools/wt901c_check.py -p /dev/ttyUSB0 -b 115200                  # monitor: expect ~200 Hz
```
Default is 10 Hz with a 20 Hz filter; at 9600 baud the link carries ~20
packets/s. 6-axis mode drops the magnetometer (useless next to motors); yaw
comes from the camera. `--vertical` only fixes the roll/pitch *display* for a
sensor mounted on its side — the leveling code uses the raw gravity vector and
does not care how the IMU is mounted; the two wizards below absorb any
mounting angle.

## 2. Teleop and the four wizards

```bash
python src/teleop/spacemouse_teleop.py --dry-run                    # no arm, real puck/IMU/camera
python src/teleop/spacemouse_teleop.py --can can0 --fw v112 --v-lin 0.05 --v-ang 0.3
python src/teleop/spacemouse_teleop.py --can can0 --fw v112 --imu /dev/ttyUSB0 --camera --gripper
python src/teleop/spacemouse_teleop.py --sim --free                 # Isaac Sim (see §5)
```

| key / button | action |
|---|---|
| btn0 (hold) / `f` | fine mode ×0.2 |
| btn1 / `l` | LOCK (roll/pitch 0, yaw only) ↔ FREE (6 DoF) |
| SPACE / `S` / `q` | hold / resync target to the arm / quit |
| `s` (또는 `X`) | 레일 정지 |
| `E` | 패널 **팔 비상정지** 해제 (패널 "해제" 버튼과 같음) |
| `p` | save point → `src/data/waypoints/sm_*.json` (nero_cli format) |
| `t` | save **station** → `src/data/stations/st_NN.json` (pose + tag snapshot if seen) |
| `a` | set the last station's **approach** = current pose (drive to the grasp pose first) |
| `r` / `e` | path / episode recording → `src/data/paths`, `src/data/episodes` (npz + json) |
| `g` | gripper open / close |
| `v` | tags in view + the correction toward the last station (live check of the alignment) |
| **`m`** | **MOUSE MAP wizard**: arm moves 1.5 cm along each TCP axis, you push the puck that way |
| **`c`** | **CAMERA wizard**: tag in view, ±2 cm / ±6° moves → `T_tool_cam` |
| **`k`** | **IMU MOUNT wizard**: arm tilts ±4° by itself (~8 s) → `R_tool_imu` |
| **`i`** | **IMU LEVEL**: tool / gripped plate resting flat on the optical table NOW → level reference |

Order on a new setup: `m` → `k` → rest the gripper (or a plate held in it) flat on the
table, `i` → put a tag in view, `c`. All four write `src/data/nero_setup.json`; the
teleop and the demo read it. `i` is the one that defines "level" — it does not matter
how crooked the IMU sits, only that the tool is truly flat at that moment.

### IMU leveling (LOCK + --imu)
The lock becomes closed-loop: the IMU's tilt error is integrated into the
commanded orientation (gain 1/s, capped at 6°), only while the arm is
quasi-static. The tool is then level **in reality**, not just in FK —
offline test: a 2.5° sag ends at 0.03°, and stays < 0.01° after a 10 cm carry.

## 3. Teaching a pick-and-place

1. Print `tools/make_tags.py --size 30 --out tags.pdf` at 100 %; glue one tag flat on
   each station (nest / rack) where the tool camera sees it from 10–25 cm.
2. Drive above the pick spot (`v` shows the tag). `t` → `st_01` with the tag snapshot.
3. Drive down into the grasp pose (fine mode). `a` → approach stored relative to `st_01`.
4. Same for the place spot → `st_02`, and a home pose `t` → `st_00`.
5. Edit `src/data/recipes/demo1.json` (names, gripper, speeds) and run:

```bash
python src/demo/run_demo.py --recipe src/data/recipes/demo1.json --dry-run        # fake arm first
python src/demo/run_demo.py --recipe src/data/recipes/demo1.json --imu /dev/ttyUSB0 --camera --gripper --step
```

How `align` works: the station stores how the tag looked from the camera when
the TCP was where you wanted it; at run time the TCP is moved until the tag
looks the same. The goal lives in the camera frame, so joint backlash and sag
drop out and `T_tool_cam` only sets the direction of each step (a few degrees
of error there just costs an iteration). Offline: 21 mm start error → 0.4 mm
true error in 4 iterations; approach lands within 0.4 mm.

### Rack grid (one teach for 24 nests)
Each nest carries its own tag (id = slot number) at the same spot relative to the
nest — put them in the bed-plate CAD with `tools/make_tag_stl.py` (import the
`*_black.stl` into Fusion and cut it from the top face; the top face in white PLA)
or print standalone 40 mm plates face down and glue them. Then teach only
slot 1 (`t`, drive down, `a`), slot 2 (`t`) and slot 7 (`t`) and use
`src/data/recipes/rack_1_to_10.json`: the `grid` step derives every nest's pose
from the two pitches and reuses slot 1's tag snapshot and approach, so
alignment is always against the tag right next to the target nest. Offline
test: pick slot 1 → place slot 8, 0.25 mm camera residual.

## 4. Testing without the arm (desk rig)

`--dry-run` replaces only the arm. The puck, the IMU and the D405 are real if
you pass them, so on a desk you can: check the puck map (`--calib`), watch
`[hud] imu tilt` while tilting the EE assembly by hand after `i`, hold the
camera over a printed tag and press `v` to see detections and the live
correction toward a saved station. The wizards `m k c` need the arm (they move it).

## 5. Isaac Sim

Import `assets/nero/urdf/nero_description.urdf` once in the Isaac GUI (fix base,
position drives), save as USD, then:
```bash
~/isaacsim/python.sh tools/isaac_nero_bridge.py --usd ~/nero_sim/nero.usd --prim /World/nero \
                     --offset 0 0.012 0 0.018 0 0.02 0.01        # hidden backlash/sag
python src/teleop/spacemouse_teleop.py --sim --free
python src/demo/run_demo.py --recipe src/data/recipes/demo1.json --sim --yes
```
`--offset` makes the reported joints differ from the simulated ones, so the FK
error of the real arm is reproduced and the IMU/camera corrections can be
exercised (add an IMU-like sensor and a camera prim under `link7`, or keep
using the FakeIMU/FakeCamera of `--dry-run` for those parts).

## Recorded episode columns
`t, q_cmd, q_meas, p, rpy, R, R_sent (incl. IMU correction), mouse, v_base,
locked, fine, buttons, ik_ok, gripper_open, imu_accel, imu_gyro, imu_angle,
imu_tilt_deg` per cycle. `p, R` (absolute TCP target) is the action label for
imitation learning; add camera frames with a separate recorder joined on `t`.

## 호텔에서 투명 24/96웰 플레이트 픽 보정 (선택)

호텔에 고정된 AprilTag로 hover에 정렬한 뒤, FastSAM과 OpenCV로 플레이트 **본체 림**을 찾아 평면 이동과 yaw를 보정한다. 두 규격 모두 바깥 림을 사용한다. 웰 개수 판별, 가려진 모서리 복원, 파지 후 미끄러짐 측정은 지원 범위 밖이다. 정확도는 실제 카메라 시점에서 측정해야 한다.

### 사진부터 확인

기존 텔레옵을 `--camera`로 실행하고 정지한 hover에서 **대문자 V**를 누르면 화면 회전과 오버레이를 적용하기 전 사진이 `src/data/logs/hover_*.png`로 저장된다. 독립적인 Python 환경에서 사진만으로도 검출을 볼 수 있다. 텔레옵에도 적용할 때는 `tools/start.sh`가 사용하는 Python 환경에 같은 패키지를 설치한다. 기존 OpenCV AprilTag 지원도 유지한다.

```bash
python -m pip install 'ultralytics>=8.3,<9'
mkdir -p ~/models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt -o ~/models/FastSAM-s.pt
python tools/plate_check.py --model ~/models/FastSAM-s.pt --image hover.png
```

사진 경로는 실제 저장된 파일로 바꾼다. 한 칸의 플레이트 전체를 감싸도록 박스를 그리고 Enter를 누르면 ROI와 픽셀 중심을 출력하고, 검출한 네 변을 보여준다. 끝점이 실제 본체 네 모서리에 맞는지 확인한다. ROI는 원본 영상의 `X Y 폭 높이`다. GUI가 없으면 `--roi X Y W H --output overlay.png`를 지정한다. `--image`를 생략하면 다른 프로세스가 사용 중이지 않은 D405에서 한 프레임을 읽는다. 이 도구는 로봇에 연결하지 않는다.

### 티칭과 재생

현장값으로 아래 환경변수를 설정한다. `TAG_ID`는 호텔 프레임에 붙인 태그 ID, `ROI`는 미리보기에서 출력한 네 정수다. `RIM_MM`은 **세계 수직 방향으로 본체 림 높이에서 태그 중심 높이를 뺀 값(mm)**이다. 림이 낮으면 음수다. 태그의 영상 y좌표 또는 카메라로부터의 거리를 쓰지 않는다. 태그 크기, 세계 수직 및 카메라 장착변환은 해당 설치에서 보정한 값을 사용한다.

```bash
bash tools/start.sh --camera --view --xl430 --plate-model ~/models/FastSAM-s.pt \
  --plate-pick-id "${TAG_ID:?set fixed hotel tag ID}" --plate-roi ${ROI:?set X Y W H} \
  --plate-rim-mm "${RIM_MM:?set measured signed height in mm}"
```

- 플레이트를 호텔에 둔 채 그리퍼를 연 상태로 정상 파지 위치에 맞추고 `h`를 누른다. 그리퍼만 hover로 올라가야 한다. 지정한 태그가 주 태그이고 완전한 림이 검출된 경우에만 해당 `pick_*.json`에 기준을 저장한다. 본체 림 실측이 기본 127.76 × 85.48 mm와 다르면 `--plate-size-mm 긴변 짧은변`을 지정한다. 다른 종류의 픽을 티칭할 때는 별도로 실행한다.
- 수동 재생은 기존 실행 옵션에 `--plate-model ~/models/FastSAM-s.pt`를 추가하고 **스테이션 복귀 → d → g → u** 순서로 진행한다. 레시피도 `run_demo.py --camera --plate-model ~/models/FastSAM-s.pt`를 기존 인자와 함께 사용한다. ROI, 림 높이, 기준 자세는 스테이션에서 읽는다.
- 플레이트 기준이 있는 픽에서는 태그 정렬 후 같은 프레임의 고정 태그와 플레이트 외곽을 사용한다. 최대 한 번의 XY/yaw 이동 후 새 영상의 잔차가 1 mm와 0.5° 이내일 때만 저장된 상대 접근을 실행한다. 이는 검출 결과의 허용값이다. 기존 태그 하강 정렬을 다시 수행하면 물체 보정이 취소되므로 이 픽에서만 상대 접근을 사용한다. 수동 운전에서는 `at grasp pose`를 확인한 뒤 `g`를 누른다.
- 림이 선반/핑거에 가려지거나, 크기가 맞지 않거나, 고정 태그를 잃거나, TCP 보정이 8 mm 또는 4°를 넘으면 하강을 중단한다. 보정 이동의 충돌 여유는 실제 슬롯 기준으로 확인한다. 모델 옵션이 없는 기존 스테이션과 플레이스는 기존 경로를 사용한다.

이 구현은 RoboCulture의 플레이트 외곽 정렬 방법에서 아이디어를 얻어 NERO용으로 새로 작성했다. FastSAM의 박스 프롬프트, 태그 기준 수평면 투영, 림 실측 검증을 사용한다. FastSAM 가중치는 별도로 받는다. [RoboCulture 논문/코드](https://github.com/ac-rad/roboculture) · [Ultralytics FastSAM](https://docs.ultralytics.com/models/fast-sam/)

## 분산 실행: Jetson(로봇 옆) + 데스크톱(비전) — 선택

로봇 주변기기(USB-CAN, D405, SpaceMouse, 그리퍼 OpenRB, IMU)는 전부 **Jetson**에 꽂고, 데스크톱과는 랜선 한 가닥으로 직결한다. 옵션 `--vision-listen`을 안 주면 지금까지와 똑같이 한 컴퓨터에서 돈다(`tools/start.sh --camera` 그대로).

| 어디서 | 하는 일 |
|---|---|
| Jetson | SpaceMouse, 100 Hz 루프·IK·CAN, 그리퍼·IMU, D405 프레임 획득(**정렬 안 함**), DepthGuard(자기 raw depth로 로컬 계산), 스테이션·경로·레시피·`nero_setup.json` 저장 |
| 데스크톱 | `tools/vision_pc.py`: raw depth→color 정렬, AprilTag 검출, (요청 시) FastSAM 플레이트 림, 영상 창 |

기존 로컬 모드에서는 teleop 프로세스 안의 카메라 스레드가 매 프레임(30 fps) `rs.align`(CPU) + 전체 프레임 aruco + PnP + (`--view`면) `imshow`를 했다. 분산 모드에서 Jetson은 프레임을 잡아 복사·전송만 한다.

**동작 방식**
- PC가 "준비됨"을 보낼 때만 Jetson이 **가장 최신 프레임 1장**을 보낸다(전송 중 최대 1장, 큐 없음). 느린 PC는 프레임을 건너뛸 뿐 옛 장면이 쌓이지 않는다.
- 프레임마다 Jetson이 `id`와 Jetson `monotonic` 획득 시각을 붙이고, PC는 그대로 돌려준다. 지연은 Jetson 시계로만 계산한다(PC는 자기 처리 시간만 ms로 보고).
- 100 Hz 루프는 캐시된 값만 읽는다. PC가 꺼지거나 선이 빠져도 퍽 조작은 그대로다(테스트: PC 프로세스를 SIGSTOP한 상태에서 3 s 루프, 시작 지연 최대 < 50 ms 확인).
- `t`/`h`/`j`/`d`/`b`·숫자/`c`/`v`는 시작 전에 비전 상태를 확인하고, PC 미연결·결과 1 s 이상 끊김·D405 무응답이면 **이유를 출력하고 시작하지 않는다**. 동작 중 결과가 `--vision-timeout`(1.5 s) 안에 안 오면 정렬/카메라 하강은 그 자리에서 실패로 멈춘다 — 카메라 하강은 "태그 가림"과 "데이터 없음"을 구분해서, 데이터가 없으면 blind로 계속 내려가지 않는다.
- 태그 정렬과 `d`는 **호출 이후에 획득된** 프레임의 결과만 쓴다. 플레이트는 정지 시각 이후에 획득된 **한 프레임**에서 태그와 림을 같이 계산해 돌려준다(보정 이동 후 재검출도 새 정지 시각 기준).
- DepthGuard(`--transit-mm`을 줄 때만 쓰임)는 depth가 없거나 0.5 s보다 오래되면 transit을 시작하지 않거나 그 자리에서 멈춘다(로컬 모드도 동일하게 바뀜 — 예전엔 조용히 감시를 건너뛰었음).
- 캘리브레이션은 Jetson 한 곳에만 있다: 연결 시 Jetson이 D405 color/depth intrinsics, depth→color extrinsics, depth scale(Z16 단위), `nero_setup.json`의 태그 크기·후보를 PC로 보낸다. PC에서 식별한 태그 크기는 결과와 함께 Jetson으로 돌아온다. PC에는 설정 파일이 없다.

**대역폭(계산값, 실측 아님)** — 1280×720 한 프레임: BGR8 2.76 MB + Z16 1.84 MB = 36.9 Mbit.
기본은 `--vision-color raw --vision-fps 15` ≈ 553 Mbit/s: 인코딩 CPU 0, 색 무손실(로컬 모드와 같은 픽셀 → 티칭 스냅샷·ROI·투명 림 검출 조건이 그대로), depth는 항상 raw Z16. 해상도는 유지(ROI 픽셀 좌표 보존). 30 fps가 필요하거나 링크가 모자라면 `--vision-color jpeg --vision-jpeg-quality 95`(색만 손실 압축, Jetson CPU에서 인코딩). JPEG는 태그 코너 서브픽셀과 투명 림 경계를 미세하게 바꿀 수 있으므로, 쓰려면 같은 hover에서 raw/jpeg의 `v` 결과와 플레이트 잔차를 비교한 뒤에 쓴다. 정렬은 `average_detection`이 결과 6개를 기다리므로 전송 fps가 낮을수록 정렬 1회가 느려진다.

### A. 1회 준비

**데스크톱에서** (현재 데이터 백업 → 네트워크 → 데이터를 Jetson으로 복사)
```bash
cd ~/nero-teleop
tar czf backup/data_before_jetson_$(date +%Y%m%d).tar.gz src/data/nero_setup.json src/data/stations src/data/paths src/data/recipes src/gripper_cal.json
# 직결 IP (유선 NIC 이름은 ip -br link 로 확인, 이 데스크톱은 enp11s0). 게이트웨이 없음 → 인터넷은 기존 Wi-Fi 그대로
sudo nmcli con add type ethernet ifname enp11s0 con-name nero-link ipv4.method manual ipv4.addresses 192.168.50.1/24 ipv6.method disabled
sudo nmcli con up nero-link
# 비전 패키지: 기존 ~/venv에 이미 있음. 새로 만들 때만:
#   python3 -m venv ~/venv && ~/venv/bin/pip install -U pip && ~/venv/bin/pip install -r requirements-pc.txt
# 플레이트(FastSAM)까지 PC에서: requirements-pc-plate.txt 의 안내대로 torch(CPU 또는 CUDA) → ultralytics
bash tools/env_check.sh --pc                     # cv2.aruco.ArucoDetector / torch CUDA 유무 확인
```
Jetson 준비(아래)가 끝난 다음, 실제 쓰던 데이터를 Jetson으로 복사한다. **git clone한 기본값이 아니라 이 데스크톱의 파일이 정본**이다(커밋 안 된 `nero_setup.json`·`gripper_cal.json` 변경, 추적 안 된 스테이션, git 제외된 `paths/*.npz` 포함):
```bash
rsync -av --relative src/data/nero_setup.json src/data/stations src/data/paths src/data/recipes src/gripper_cal.json \
  <jetson-user>@192.168.50.2:nero-teleop/
```
이후로는 **Jetson 쪽이 정본**이다(`i`/`k`/`c`/`m` 위저드와 `h`/`j`/`w` 티칭이 거기에 쓴다). 데스크톱의 사본은 더 이상 갱신되지 않으니 데스크톱에서 다시 teleop를 돌릴 거면 먼저 Jetson에서 같은 rsync로 되가져온다. PC에는 캘리브레이션 파일이 필요 없다.

**Jetson에서** (JetPack 6 / Ubuntu 22.04 / Python 3.10 기준. x86 `~/venv`는 복사하지 말고 새로 만든다)
```bash
sudo apt update && sudo apt install -y python3-venv python3-dev git can-utils rsync libhidapi-hidraw0
git clone https://github.com/jjsoh01/nero-teleop.git ~/nero-teleop && cd ~/nero-teleop
python3 -m venv ~/venv && ~/venv/bin/pip install -U pip && ~/venv/bin/pip install -r requirements-jetson.txt   # torch/ultralytics 없음
sudo cp tools/udev/99-hidraw-permissions.rules tools/udev/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
sudo usermod -aG dialout,plugdev $USER          # 로그아웃/로그인 후 적용
# 직결 IP (NIC 이름은 ip -br link 로 확인)
sudo nmcli con add type ethernet ifname <jetson-eth> con-name nero-link ipv4.method manual ipv4.addresses 192.168.50.2/24 ipv6.method disabled
sudo nmcli con up nero-link && ping -c3 192.168.50.1
bash tools/env_check.sh                         # 아래 항목 확인
```
`tools/start.sh`는 `PY=${PY:-$HOME/venv/bin/python}`를 쓴다 → 위 venv 경로 그대로면 설정할 것 없음.

`env_check.sh`가 보여주는 것(읽기만 함):
- **CAN**: CAN 인터페이스마다 이름·드라이버·상태. USB 어댑터는 `driver=gs_usb`. Jetson 내장 CAN(`mttcan`)이 로드돼 있으면 USB 어댑터가 `can1`일 수 있다 → `CAN=can1 bash tools/start.sh ...`. `gs_usb kernel module: NOT FOUND`면 이 커널에 모듈이 없는 것(커널 모듈 빌드 필요). 수동: `ip -br link | grep can`, `ethtool -i can0`.
- **D405**: `pyrealsense2`로 장치 이름·시리얼·펌웨어·**USB 타입**(3.x여야 1280×720 color+depth 가능). 수동: `~/venv/bin/python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.name) for d in rs.context().query_devices()])"`. PyPI에 aarch64용 `pyrealsense2` 휠이 있음(2.59.2 cp310 확인); 설치가 안 되는 Python/JetPack 조합이면 librealsense를 `-DBUILD_PYTHON_BINDINGS=ON`으로 소스 빌드.
- **SpaceMouse**: 3Dconnexion hidraw 노드의 읽기/쓰기 권한(udev 규칙 + `plugdev`). 없거나 안 잡혀도 텔레옵은 켜짐(2026-12-22): 경고만 내고 패널·키·사이클은 그대로, 0.5 s마다 다시 찾아서 나중에 꽂으면 바로 잡힘(`--calib-mouse`만 마우스 필수).
- **그리퍼/IMU**: `/dev/serial/by-id/*ROBOTIS*`(OpenRB-150), `/dev/ttyUSB*`(WT901C) 권한(`dialout`). 레일 Uno는 `/dev/ttyACM0`.
- **ArucoDetector**: `cv2.aruco.ArucoDetector`로 AprilTag 36h11 검출기 생성 가능 여부. 분산 모드에서 태그는 PC가 처리하므로 PC에서 `--pc`로 확인한다(Jetson에도 같은 opencv-contrib이 있으면 로컬 모드로 되돌릴 수 있음).

FastSAM을 **Jetson에서** 돌리고 싶을 때만(분산 모드에선 불필요): `cat /etc/nv_tegra_release`, `dpkg-query -W nvidia-jetpack`로 JetPack 버전을 확인하고, NVIDIA가 그 JetPack용으로 배포한 PyTorch 휠 + 그에 맞춰 빌드한 torchvision을 설치한 뒤 `ultralytics`를 넣는다. 설치 후 `~/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`가 `True`인지 확인 — pip가 PyPI의 일반 aarch64 torch로 바꿔 깔면 GPU를 못 쓴다.

### B0. 조작 패널 (GUI, 권장) — 터미널 3개 대신 브라우저 한 화면
```bash
cd ~/nero-teleop && ~/venv/bin/python tools/gui_pc.py      # 데스크톱에서. 브라우저로 http://127.0.0.1:8765
```
- 화면 왼쪽 반은 제어 버튼 전부, 오른쪽 반 위는 **손목 카메라**: 패널이 `vision_pc.py --stream 127.0.0.1:8766` 으로 띄워, 태그·플레이트 윤곽·텔레옵 안내가 그려진 화면과 그 옆에 **뎁스 영상**(컬러에 정렬, 7~50 cm 컬러맵: 빨강 가까움·파랑 멂·검정 데이터 없음, 위에 유효 비율·가운데 + 거리 mm)을 나란히 MJPEG(≤12 fps, 1280 px)로 보여준다. 뎁스 빼려면 `vision_pc.py --stream-no-depth`. 보는 사람이 있을 때만 별도 스레드에서 그리고 인코딩해서 비전 처리 속도엔 영향 없음. 예전 cv2 창도 같이 띄우려면 `tools/gui_pc.py --vision-window`.
- 카메라 칸 오른쪽 위 **● 녹화**: RGB | 뎁스 | 3D 뷰를 1920×360 띠 하나(각 640×360, 16:9)로 30 fps 녹화 → 정지하면 `nero_aux_<시작시각>.webm` 다운로드. 직접 찍은 16:9 영상 아래에 붙여 편집하는 용도. `시각` 체크 시 왼쪽 아래에 벽시계(ms)를 박아 싱크 맞추기용. 3D는 패널 화면을 16:9로 가운데 잘라 쓰므로 팔이 가운데 오게 시점을 맞출 것. 녹화 중엔 패널 탭을 앞에 둘 것(뒤로 가면 브라우저가 프레임을 줄임). 카메라 화질은 스트림 그대로(≤12 fps).
- 오른쪽 반 아래는 **실시간 3D 팔**: 텔레옵이 측정 관절각을 20 Hz로 보내고, AgileX 공식 URDF·STL(`agilexrobotics/agx_arm_urdf`, MIT)로 그린다(우리 MDH FK와 일치 확인). 명령 자세가 측정과 다르면 파란 반투명으로 겹쳐 보임. 처음 한 번 데스크톱에서 `bash tools/fetch_nero_urdf.sh`(→ `assets/nero/`, git 제외, ~11 MB). 마우스: 드래그 회전, 우클릭/Shift 드래그 이동, 휠 확대, 더블클릭 다시 맞춤.
- 위 칸에서 옵션(카메라·그리퍼 힘·레일·IMU 모드·hover mm·추가 옵션) 고르고 **텔레옵 시작 → 비전 시작 → 레일 연결 시작**. 텔레옵은 ssh로 Jetson에서 `nohup`으로 뜨고(`--control-listen 192.168.50.2:5812` 자동 추가), 출력은 Jetson `src/data/logs/gui_teleop.out`. 패널을 닫아도 텔레옵은 계속 돈다 → "텔레옵 종료" 버튼(`q`)으로 끈다. vision_pc / rail_pc 는 패널 프로세스의 자식이라 패널을 끄면 같이 꺼진다(레일은 정지).
- 스테이션 버튼 옆 ✎ = 버튼 이름(데스크톱 `~/.config/nero-teleop/gui_labels.json`, 표시용), 🗑 = 삭제: 확인 후 Jetson에서 그 스테이션 + 그 이름이 들어간 경로(`path_*`)·레시피를 `deleted_<시각>/` 폴더로 옮긴다(영구 삭제 아님, 되돌리려면 파일을 다시 옮김). 그 스테이션에서 녹화 중이면 거부.
- 버튼은 터미널 키와 똑같은 키를 보낸다(버튼에 키 표시). 스테이션 목록은 저장된 `pick_*`/`place_*` 에서 자동으로 생김 → 누르면 그 태그로 이동+정렬. 레일 SW1~4 버튼은 `x1`~`x4`, **▲ u / ▼ d** 는 센서를 안 보는 짧은 시간 이동(0.5~5 s, 끝 센서를 넘어갔을 때 되돌리기용, 경로 녹화 중엔 거부, 이후 위치 모름), **■ 레일 정지**는 팔이 자동으로 움직이는 중에도 바로 전달된다.
- 팔이 자동으로 움직이는 동안(스테이션 이동·`d`·`u`·위저드)은 버튼이 잠기고, 그 사이 도착한 클릭은 나중에 실행되지 않고 버려진다(로그에 `ignored`). 
- **■ 팔 비상정지 (Esc)** (2026-12-18, 팔에 하드웨어 비상정지 버튼이 없어서): 헤더의 빨간 버튼이나 패널 페이지에서 `Esc`. 레일 정지처럼 자동 동작 중에도 바로 전달돼서, 경로 재생·스테이션 이동·태그 정렬·`d`·`u`·위저드를 한 주기(10 ms) 안에 끊고 팔을 **그 순간 실제 관절 위치**에 세움(가던 목표가 아니라). 레일도 정지. 걸려 있는 동안 퍽·버튼·키(`s`/`X`/`q`/`E` 빼고)·레일 명령 전부 무시, 패널 위에 빨간 띠. 풀기: 띠의 **해제**(확인 창) 또는 Jetson 터미널 `E` → 목표가 지금 자세로 다시 잡히고 퍽부터 다시 됨(끊긴 자동 동작은 다시 시작 안 함). 소프트웨어 정지라 Jetson·CAN·패널 링크가 살아 있어야 함 — 링크가 끊기면 안 먹힘(패널 위 "패널 연결" 점 확인), 전원 차단을 대신하지 못함.
- 퍽과 Jetson 터미널 키는 패널과 상관없이 그대로 동작. 링크가 끊겨도 팔은 영향 없음.
- 터미널로 직접 띄운 텔레옵에 패널을 붙이려면 `--control-listen 192.168.50.2:5812` 를 붙여 실행(접속은 `--vision-peer`/`--control-peer` IP만).
- ssh 비밀번호 없이 접속돼야 함(`ssh-copy-id 192.168.50.2`). `can0`이 내려가 있으면 start.sh 의 sudo가 비밀번호를 못 받으니 그땐 Jetson 터미널에서 한 번 `bash tools/start.sh` 로 올린다.

### B. 매번 실행 (순서대로)

**1) 데스크톱에서** — 먼저 띄워 두면 Jetson이 뜰 때까지 1 s마다 재접속을 시도한다
```bash
cd ~/nero-teleop
~/venv/bin/python tools/vision_pc.py --jetson 192.168.50.2:5810 --view
# 플레이트 스테이션도 쓸 때: --plate-model ~/models/FastSAM-s.pt [--plate-device cpu]   (기본 auto: GPU 있으면 cuda:0)
# 창: s = 원본 컬러 프레임 저장(plate_check.py --image 용), q = 종료
```
**2) Jetson에서**
```bash
cd ~/nero-teleop
bash tools/start.sh --camera --xl430 --vision-listen 192.168.50.2:5810 --vision-peer 192.168.50.1
# 플레이트 티칭: --plate-pick-id <ID> --plate-roi X Y W H --plate-rim-mm <mm>  (--plate-model은 PC 쪽에만)
# 레시피:  ~/venv/bin/python src/demo/run_demo.py --recipe ... --camera --xl430 --vision-listen 192.168.50.2:5810
# 레일(Uno가 데스크톱에): 둘 다 뒤에 --rail-listen 192.168.50.2:5811, 데스크톱에서 tools/rail_pc.py --jetson 192.168.50.2:5811
```
`--view`는 Jetson에선 무시되고 창은 PC에 뜬다(teleop 오버레이 문구도 PC 창에 표시). HUD에 `vision 15/30 fps 40 ms`(결과/획득 fps, 획득→결과 평균) 또는 `VISION DOWN: 이유`가 나온다. `--vision-listen`은 직결 IP에만 바인딩하고 `--vision-peer`로 PC IP만 받는다(이 결과가 팔을 움직이므로). Jetson에 ufw를 켰다면 `sudo ufw allow from 192.168.50.1 to any port 5810 proto tcp`.

옵션: `--vision-fps 15`, `--vision-color raw|jpeg`, `--vision-jpeg-quality 95`, `--vision-timeout 1.5`, `--vision-plate-timeout 10`(CPU FastSAM이 느리면 올림), `--camera-fps 30`.

### C. 로봇을 움직이지 않고 검증 (`--dry-run`)

**같은 PC에서 (하드웨어 없음)**
```bash
~/venv/bin/python -m unittest tests.test_vision_distributed -v      # 두 프로세스 왕복, 오래된 응답, 끊김/재접속, PC 정지 중 루프 주기, 플레이트, DepthGuard
mkdir -p /tmp/x && cp src/data/nero_setup.json /tmp/x/
~/venv/bin/python tools/vision_pc.py --jetson 127.0.0.1:5810 --view &        # 터미널 1 ("PC")
~/venv/bin/python src/teleop/spacemouse_teleop.py --arm nero --dry-run --synthetic-mouse --seconds 30 \
  --camera --vision-listen 127.0.0.1:5810 --vision-source synthetic --setup /tmp/x/nero_setup.json   # 터미널 2 ("Jetson")
```
**두 장비, 실제 D405 + SpaceMouse, 팔은 가짜** — 데스크톱은 B-1 그대로, Jetson에서:
```bash
mkdir -p /tmp/x && cp src/data/nero_setup.json /tmp/x/
~/venv/bin/python src/teleop/spacemouse_teleop.py --arm nero --dry-run --camera \
  --vision-listen 192.168.50.2:5810 --vision-peer 192.168.50.1 --setup /tmp/x/nero_setup.json
```
확인: PC 창에 태그 → Jetson에서 `v`로 태그 출력 → **랜선을 뽑으면** HUD `VISION DOWN`, `v`/`b`가 이유를 출력하고 거부, 퍽으로 가짜 팔(HUD `p=`)은 계속 움직임 → 다시 꽂으면 PC가 자동 재접속. 드라이런에서도 `t`/`h`/`j`/`w`는 실제 `src/data/stations/`에 쓰므로 누르지 않는다. 끝나면 드라이런 로그(`src/data/logs/teleop_*.log`)는 지우고 `teleop_latest.log` 링크를 마지막 실전 로그로 되돌린다.

### D. 로컬 vs 분산 비교 (같은 조건)

Jetson에서 같은 길이로 두 번 돌리고 종료 줄을 비교한다:
```bash
~/venv/bin/python src/teleop/spacemouse_teleop.py --arm nero --dry-run --synthetic-mouse --seconds 120 --camera --setup /tmp/x/nero_setup.json
~/venv/bin/python src/teleop/spacemouse_teleop.py --arm nero --dry-run --synthetic-mouse --seconds 120 --camera --vision-listen 192.168.50.2:5810 --setup /tmp/x/nero_setup.json
```
```
[teleop] stopped after 12001 cycles, 0 IK rejections, N overruns (worst cycle start X ms late)
[teleop] camera (local): grab .. fps, results .. fps, grab→result .. ms mean / .. p95 / .. max (...)
[teleop] vision (PC 192.168.50.1): grab .. fps, results .. fps, grab→result .. ms ...; PC processing .. ms mean
```
`grab→result`은 두 모드 모두 Jetson 시계로 "프레임 획득 → 태그 결과 사용 가능"이다. 로컬 `--view` 창 비용까지 보려면 로컬에 `--view`를 붙인 회차를 하나 더 돈다. 마우스 커서 버벅임은 이 숫자로는 안 잡히므로 같이 체감하고, `tegrastats`/`top`으로 CPU를 본다. 실제 팔에서는 `bash tools/start.sh --camera` 와 `... --camera --vision-listen ...`을 같은 동작으로 돌리고 `q`로 끝낸 뒤 같은 두 줄을 비교한다. D405 없이 입력을 맞추려면 두 회차 모두 `--vision-source synthetic`.
