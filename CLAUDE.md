# nero-teleop — Claude 작업 맥락

AgileX Nero 7-DoF 팔을 SpaceMouse로 텔레옵하고, IMU 수평 유지 + AprilTag 카메라 정렬로
픽앤플레이스를 가르치고 재생하는 스택. 사용자는 하드웨어 앞에서 직접 테스트하며 한국어(반말)로 대화함.
답은 짧게, 실행 명령을 바로 쓸 수 있게.

## 하드웨어
- 팔: AgileX Nero 7-DoF, fw 1.12, `can0` (gs_usb, 1 Mbit/s). 드라이버 pyAgxArm, FK/IK는 `arm_models.MdhModel("nero")` (nero-control 저장소 불필요).
- IMU: WT901C, `--imu auto`로 스캔 (보통 `/dev/ttyUSB1`, 200 Hz). 툴에 옆으로 장착 → `k` 마운트 위저드로 `R_tool_imu` 추정.
- 카메라: Intel D405 + AprilTag (15/24/32 mm 검은 변 자동 구분). 외부파라미터는 `c` 위저드.
- 그리퍼: XL430/XM430 on OpenRB-150, `/dev/serial/by-id/*ROBOTIS*`. `/dev/ttyACM0`은 아두이노(우노/메가)라 거부함.
- 입력: 3Dconnexion SpaceMouse (pyspacemouse, hidraw udev 규칙).
- 레일: 아두이노 Uno(`/dev/ttyACM0`, 9600 baud, 펌웨어 "레일 지휘 v4"), 명령 `?`/`m`/`sw1~4`(SW4 = d 끝, 2026-12-08 추가)/`u,<초>`/`d,<초>`/`u,swN`/`d,swN`/`s`. 포트 열면 Uno 리셋됨. `tools/rail.py`로 제어.
- 파이썬: `~/venv` (저장소의 `.venv` 심링크). `python3` 대신 `~/venv/bin/python`.

## 실행
```bash
bash tools/start.sh --camera --view --xl430        # 실전 기본: --free --liquid --speed 40 --imu auto --imu-checkpoint
bash tools/start.sh --no-imu-loop                  # IMU 모니터만
bash tools/start.sh --imu-loop                     # 연속 실시간 레벨링 (예전 기본)
~/venv/bin/python src/teleop/spacemouse_teleop.py --arm nero --dry-run --setup /tmp/x/nero_setup.json   # 하드웨어 없이
~/venv/bin/python tests/test_nero_offline.py && ~/venv/bin/python -m unittest tests.test_plate_vision tests.test_vision_distributed tests.test_rail_remote tests.test_control_link   # 코드 바꾼 뒤 항상
# 조작 패널: 데스크톱 ~/venv/bin/python tools/gui_pc.py → http://127.0.0.1:8765 (텔레옵·비전·레일 시작/버튼 전부)
# 분산(선택): PC  tools/vision_pc.py --jetson 192.168.50.2:5810 --view   /  Jetson  bash tools/start.sh --camera --xl430 --vision-listen 192.168.50.2:5810
```
픽앤플레이스 재생 순서: `2` → `d` → `g` → `u` → `1` → `d` → `g` → `u` → `2` (숫자 = 스테이션의 태그 번호).
티칭: `h`(픽 hover 저장+녹화) → 이동 → `w`(중간점) → 이동 → `j`(플레이스) → 되돌아가 `w`.

## 레이아웃
- `src/teleop/spacemouse_teleop.py` — 메인 루프, 키 처리, `TeleopConfig`, 레벨링 HOLD/RELEASE, 스테이션 복귀·재생.
- `src/teleop/nero_stream.py` — 100 Hz move_j 스트리머, `FakeRobot`(드라이런).
- `src/teleop/arm_models.py` — MDH FK/IK, `connect_nero`. `wt901c.py` IMU, `xl430_adapter.py` 그리퍼, `setup_store.py` 설정 JSON.
- `src/demo/stations.py` — 스테이션/경로 저장·로드(`load_path_any`, `trim_path_to_start`). `visual_align.py` 태그 정렬·`servo_descend`. `run_demo.py` 레시피 러너.
- `src/data/nero_setup.json` — 캘리브레이션(IMU 기준, 마운트, 카메라 외부파라미터, 마우스 매핑) + history. 손으로 고치지 말 것.
- `src/data/stations/`, `recipes/`, `paths/` — 가르친 데이터 (git 포함). `logs/`, `reports/`, `*.npz`, `backup/` — git 제외.
- `tools/rail.py` — 레일 CLI/대화형 (pyserial). 레일 처음 움직이는 테스트는 사용자가 옆에 있을 때.
- 레일 연동(2026-12-05): `src/demo/rail_remote.py`(`UnoRail` 드라이버, Jetson `RailRemote`(`--rail-listen`, 포트 5811)/`RailLocal`(`--rail-port`), PC `RailRelay`) + `tools/rail_pc.py`(Uno가 데스크톱에 있을 때 중계). 키 `x`+1~4, `s`(또는 `X`) 정지, resync는 `S`. **팔이 레일 위에 있음**: 경로 녹화 중 레일 이동은 `rail_path.py`가 샘플 번호로 기록(`rail0`, `rail_events`)하고 재생 때 같은 지점에서 출발·그 구간 팔은 도착 대기(예전 사용자 결정: 티칭 속도로 시각 맞춘 동시 재생 → 2026-12-22 사용자: 팔만이라도 빠르게 → 그 구간도 `follow_smooth`(재생 상한·S자·양 끝 느림 규칙 그대로), 먼저 끝나고 레일 기다림; 티칭 시간에 맞춰 늘리기 `--rail-arm-paced`(`fill=True` → `smooth_path(min_duration=)`, 12-22 잠깐 기본이었다가 사용자: 다시 느려짐 → 기본 끔); 롤백 `--rail-arm-taught`. 레일 속도는 펌웨어, 명령 없음). 기록 없는 레일 차이는 레일 먼저(팔 정지). 스테이션 `rail` 필드. 센서 사이 정지(2026-12-07): 이동 중 `s` → 위치 = "출발위치 d12.30:SW2"(시간 추정, 엔코더 없음; `rail_remote.spot/parse_pos/span`), 이벤트에 `via`=[dir, s]·`ran_s`, 재생은 같은 시간 이동 `d,12.30`, 역방향은 반대 방향 `ran_s`. 펌웨어: 리셋 후 첫 명령 `Unknown`(→ 열자마자 `s` 프라이머), 센서 이동은 방향 필수(`u,swN`/`d,swN`), 상태 `위치: SWn|모름 | 정지 상태|이동 중`. 테스트 `tests/test_rail_remote.py`(가짜 Uno).
- 조작 패널(2026-12-06): `tools/gui_pc.py`(데스크톱, stdlib HTTP 127.0.0.1:8765 + `tools/gui/panel.html`; tkinter/Qt 없음) ↔ Jetson 텔레옵 `--control-listen HOST:5812`(`src/teleop/control_link.py`, JSON 줄). 버튼 = 터미널 키 그대로, 상태 4 Hz·로그 전달, 루프가 막혀 있던 동안 온 클릭은 버림(STALE 0.5 s), 레일 정지만 urgent(링크 스레드에서 즉시). 패널이 텔레옵을 ssh `nohup setsid`로 띄움. `x` 다음 숫자는 레일 없어도 태그 이동으로 넘어가지 않음. 테스트 `tests/test_control_link.py`. 오른쪽 절반 3D 뷰: `pose` 메시지(q/qc/up, 20 Hz) + `assets/nero/`(`tools/fetch_nero_urdf.sh`, agx_arm_urdf@680fa92, git 제외) URDF·STL을 순수 WebGL로 렌더 — URDF FK = MDH FK(검증됨). 레일 ▲u/▼d = `{"cmd":"rail_jog","dir","s"}` → `rail_jog`(시간 이동, 녹화 중 거부). 스테이션 🗑 = `{"cmd":"delete_station"}` → 루프에서 `stations.trash_station`(스테이션+경로+레시피를 `deleted_<시각>/`로 이동, 복구 가능). 손목 카메라: `vision_pc.py --stream`(`vision_node.MjpegStream`, 시청자 있을 때만 별도 스레드 인코딩) → 패널 오른쪽 위(2026-12-19부터: 오른쪽 반 = 카메라 위·3D 아래, 왼쪽 반 = 제어 전부), 컬러 | 정렬된 뎁스(`vision_node.depth_view`, 7~50 cm JET) 나란히(2026-12-09, `--stream-no-depth`로 끔). 패널 녹화(2026-12-10, 사용자 배치 ④: 직접 찍은 16:9 영상 아래 띠): `#rec` → 캔버스 1920×360(RGB|뎁스|3D 각 640×360, cover 크롭, 선택 벽시계) `MediaRecorder` webm 다운로드, 카메라는 `<img>` MJPEG를 캔버스에 그리면 첫 프레임만 나옴 → 녹화 중 따로 `fetch`로 multipart 파싱(Content-Length) → `ImageBitmap`(스트림이 ACAO *). 데모: `gui_pc.py --demo`(프로그램 시작 버튼 막힘) + 로컬 `--dry-run --control-listen 127.0.0.1:5812`.
- 재시작 직후 스테이션 이동: `last_station` 없으면 `_guess_last_station`(팔이 녹화 경로에서 0.25 rad 이내면 그 경로 출발점으로 간주, 2026-12-08 — 재시작 후 플레이스가 경로 무시하고 직행하던 문제).
- 플레이스 결합 상대 픽(2026-12-10): 숫자 키로 픽 스테이션에 가면 `_last_pick` 설정(재시작 뒤 `h` 없이 j·w 해도 그 픽과 결합). `_last_pick` 없으면 `_compose_via_mid`는 가장 최근 `path_pick_*_to_mid`(mtime) — 예전엔 이름순 마지막(pick_31)이라 엉뚱한 픽과 결합.
- 위치만 다시 잡기 `H`(2026-12-11, 사용자 요청: 저장 위치가 자꾸 틀어짐): `teach_hover(pose_only=True)` — 보이는 태그의 기존 pick/place만 덮어씀(hover·태그·grasp 스냅샷·approach·rail), 경로·mid·레시피·`path_rec` 건드리지 않음. 패널 버튼 있음.
- 스테이션 태그 정렬 6축(2026-12-18, 사용자 요청·시연 12-23 전): `visual_align.FULL_6DOF`(기본 True) — LOCK 스테이션도 roll/pitch까지 정렬(`tol_deg` 기본 0.5°, yaw-only면 0.3°), `servo_descend` 마지막 정렬도 동일. 롤백 `--align-yaw-only`(teleop·run_demo, 패널 추가 인자). 근거: 전원 켠 채 6일 뒤 pick_31·place_27 pre-pose 11~16 mm/2.7~6°, 같은 세션 안은 1~3 mm(IK 아님, 관절 엔코더 드리프트 추정; 태그는 랙·테이블 고정, 캐리지 유격 없음), yaw-only는 1~2.5° 기울기 남김. 테스트 `test_align_6dof_tilt`.
- 태그 정렬 보정 이동 부드럽게(2026-12-18, 사용자 관찰: 퍽 미세 조작은 부드러운데 정렬은 딱딱 끊겨 튐): `visual_align.SMOOTH`(기본 True) — `move_tool(a=ALIGN_A_LIN 0.05 m/s², alpha=ALIGN_A_ANG 0.5 rad/s²)`(`nero_stream.move_line`의 min-jerk 시간 하한 √(5.77·d/a)), `servo_descend` 스텝·`apply_relative`(블라인드 d/u)도 `_acc_kw()`로 같은 상한, 대기는 `NeroStreamer.settle`(측정 관절이 0.15 s 동안 4e-4 rad 안, 최대 `SETTLE_MAX_S` 1.5 s; |q_meas−q_cmd|가 아니라 움직임으로 판단 — 중력 오프셋). 예전엔 1 mm 보정 0.05 s(2.6 m/s²) + 0.35 s 고정 대기 → 로그에 0.45→2.18 mm 같은 튐. `detect()`는 호출 뒤 새 프레임만 돌려줌(로컬 seq, 원격 시각). 롤백 `--align-jerky`. 하드웨어 미검증. 테스트 `test_align_smooth_steps`.
- 팔 소프트웨어 비상정지(2026-12-18, 사용자 요청: 팔에 E-stop 버튼 없음): 패널 빨간 버튼/Esc → urgent `arm_stop`(링크 스레드) → `NeroStreamer.estop`(Event) set + 레일 stop. 스트리밍 스레드가 `estop_active()`에서 첫 확인 때 `q_cmd := q_meas`로 고정, `_loop`·`track`·`send_joints`·`settle`이 거부(`last_reject="E-STOP"`), `hold`는 고정값 유지. teleop `step`은 래치 중 퍽 무시, 키는 `s`/`X`/`q`/`E`만, `rail_jog`·`_rail_to` 거부. 해제 = urgent `arm_release` 또는 키 `E` → 루프에서 `estop_release()`(resync) + `_sync_target(fold=False)`. 상태 `estop`, HUD "E-STOP". 테스트 `test_estop`(+ 드라이런 링크 e2e 확인). 링크 의존이라 하드웨어 E-stop 대체 아님.
- 재생 양 끝 느리게(2026-12-18, 사용자: 픽에서 뽑는 속도 너무 빠름): `path_smooth.follow_with_slow_ends` — 재생의 첫 arm-only 구간 앞·마지막 구간 뒤 `--replay-slow-mm`(50) 안은 스무딩 없이 녹화 경로를 `retime_cartesian`(TCP ≤ `--replay-slow-speed` 15 mm/s, 0.05 m/s²)으로, 가운데만 `smooth_path`(관절 `--replay-qdot` 2.0 rad/s·`--replay-qddot` 4.0 rad/s², 사용자: 이동 느리다는 평 → 2배씩 0.25/0.5 → 0.5/1.0(12-21) → 1.0/2.0 → 2.0/4.0(12-22); 가감속 S자 `--replay-ease` 0.3 s(12-22 사용자: 타다닥) = `path_smooth.ease`(시간 축 이동평균 2번, 양 끝 고정·정지, 속도·가속도 상한 넘지 않음, 굽은 곳 5 mm 넘게 깎으면 절반으로; 실제 경로 최고 가속도 6~10 → ~3 rad/s²), `0` = 사다리꼴; 양 끝·d/u·정렬은 그대로). teleop·run_demo 공용. 근거: pick_30→place_2 뽑기 녹화 6.3 s → 재생 1.7 s, 최고 57 mm/s, 27 mm에서 옆 5 mm. `0` = 롤백. 테스트 `test_replay_slow_ends`. `retime_cartesian`: 0.1° 균일 재샘플 + 1° 가우시안(끝 고정), ds = max(TCP, 0.2 m/rad × 관절) → 관절 ≤ 0.075 rad/s(손목 떨림 수정: 예전 j5 22°/s, 1400°/s²). 관절 60° 넘게 떨어지면 거부(`swing_max_deg`). 느린 랙 구간은 `rot_corr.hold`=True(`_transit_leveler`: R_corr 유지, 적분 안 함 — 까딱거림 의심: LevelController는 v<30 mm/s·IMU 정지일 때만 적분 → 느린 구간·굽은 곳·레일 대기에서 몰아서 보정). A/B·롤백 `--no-transit-level`(이동 중 IMU 끔), trim의 TCP 최근접은 30 mm 안일 때만(레일 손으로 옮긴 뒤 110° 스윙 버그). 같은 구간에서 `fit_ends`: 시작은 (q_cmd − q[0]), 끝은 (`ik_near(q[-1], fk(station.q))` − q[-1])를 smoothstep으로 페이드(드리프트 보정, 5° 초과 거부, `--replay-no-fit` 롤백). 팔꿈치 갈래가 다르면(`other_elbow`: TCP가 시작점 30 mm/10° 안, 관절 5° 초과) 관절 재생 대신 `NeroStreamer.follow_pose_path`(녹화 q → FK 포즈를 track, `pose_warp`로 양 끝 맞춤, 랙 구간은 널스페이스 그대로, 밖은 q_pref=녹화 q·ns 0.3 rad/s), 레일 구간은 `follow_raw`. `trim_path_to_start(fk=)`는 관절 최소가 5° 넘으면 TCP 최근접. 2026-12-18 pick_31: H가 다른 갈래(35°)로 저장 → 예전 재생 시작 goto가 랙 안에서 휘두름(사용자 E-stop). 널스페이스로 갈래 전환 불가(j3/j6 한계) 확인, 사용자 결정(재녹화 없이, 옵션 ①): 툴 경로 재생 — 몸통은 녹화와 다를 수 있음(place_27 근처 j1 한계). 원인: 퍽 `ns_rate` 0.05 rad/s 드리프트 + j2≈0 어깨 특이점.
- 사이클(2026-12-18, 사용자: 96·24웰 픽앤플레이스를 버튼 없이 한 번에): `run_cycle`/`_cycle_station` — 쌍마다 go → `_cycle_aligned`(2.5 mm/1.5°) → `descend`(True/False 반환, servo 마지막 1.5 mm/1.5° 안이면 통과) → 그리퍼(`_gripper_wait`, 픽 후 `grasped` 아니면 u 하고 멈춤) → `lift(align=False)`(2026-12-20 사용자: u 뒤 태그 재정렬 불필요 — 어차피 다음 경로로 떠남, 시작 오차는 `fit_ends`가 흡수; 손 `u`는 재정렬 유지). 패널 사이클 칸 `{"cmd":"cycle","spec","repeat"}`(루프 막힘), `urgent cycle_stop`(이번 쌍 끝나고), 키 `C`/`--cycle`. 녹화 없는 스테이션 쌍(96 플레이스 → 24 픽이 직행해 충돌): `replay_transit`이 `stations.compose_via_mid`(A→mid + 역 B→mid, 관절 최근접(스테이션 8 cm 밖·같은 레일) 이음, 30° 넘으면 거부 — TIPBOX↔나머지는 149°; 출발·도착 레일이 같으면 왕복 레일 이벤트 버림 — place_2→pick_25가 SW4 갔다 옴) — 예전 직행 없음. 단 마지막 스테이션에서 이미 벗어났으면(`_near_station`: hover·grasp 60 mm 밖 또는 다른 레일, 2026-12-20 — place_2 뒤 퍽·레일로 SW1 가서 31 누르니 이음 거부로 안 감) 잇지 않고 예전처럼 직행. 사이클 놓기 = `gripper.jog(+cycle_release_mm 10)`만(사용자: 완전 열기 잘 안 됨, 다른 것 하지 말 것), 픽 전 열기 없음; 픽 잡기 = `grip_by(cycle_grip_mm 10)`(최대 10 mm, 잡힘 판정 무시하고 진행 — 사용자: 물체 없이도 돌림, 실제로 잡았는데 "nothing held" 판정 나옴); `xl430_adapter`는 open/jog 실패 시 1회 재시도, `n_fail` 증가하면 사이클이 u 전에 멈춤. 패널 그리퍼 버튼 분리: `o` 열기 / `G` 잡기(`g` 토글은 터미널). `--lift-up place_27:30`(기본): 그 스테이션의 u = 월드 수직 30 mm만, 태그 정렬 없음(TIPBOX 나올 때 윗부분 닿음).
- 디스크 안쪽 잡기(2026-12-20 사용자): `--inner-grip pick_29`(기본) — 사이클에서 그 픽으로 가는 동안 `close_full`(출발 3 s 뒤 시작 `--inner-close-delay`, 사용자: 바로 닫으면 너무 이름; 조 맞물림, 픽 위에서 닫지 말 것 — 사용자), d 뒤 `open_by(cycle_inner_mm 10)` = 뚜껑 안쪽 벽을 밀어 잡기, 짝 플레이스(place_26)는 `grip_by(10)`으로 놓기, 다음 픽(팁박스)으로 가는 동안 `set_gap(닫기 전 간격)` 복구. 사이클 잡기 출력 `--cycle-grip-pct` 12 %(사용자: 7 %는 닫힘이 너무 느림, 출력 올려; `g`는 7 % 그대로). place_27 팔꿈치 충돌(같은 날): pick_31을 H로 팔꿈치 위 갈래로 저장 → 툴 경로 모드가 갈래 못 바꾸고 그대로 들어감. 사용자가 재녹화로 해결, 코드 수정 안 함(사용자: 수정하지 마).
- 최소 높이 진입 `--entry-clear pick_29:30`(기본, 2026-12-20 사용자: 디스크 픽 들어갈 때 걸림 — R 녹화 끝이 옆 41 mm·바닥 위 12 mm라 옆으로 미끄러져 들어감): `_entry_from_clear` — 마지막 레일 이동 뒤 grasp 위 30 mm 이상인 마지막 샘플에서 경로를 자르고(끝은 스테이션 드리프트만큼만 이동), 그 높이로 hover 바로 위까지 가로질러 `move_line`, 그다음 hover까지 수직(`vertical_tail`보다 우선). hover는 그대로.
- 스테이션별 hover 높이 `--hover-at place_26:30`(기본, 2026-12-20 사용자: 디스크 플레이스만 hover 30 mm): `H`(pose_only)를 그 스테이션 grasp 자세에서 누를 때만(마지막 스테이션이 그것이거나, 아니면 팔이 그 스테이션 60 mm·같은 레일 안 `_near_station` — 재시작 뒤 퍽으로 가서 H 하니 10 mm만 올라감) `hover_m` 대신 그 높이로 올려 다시 저장(태그가 다른 스테이션이면 저장 안 함). 저장된 값은 H 하기 전엔 그대로(기존 10 mm).
- 경로만 녹화 `R`(2026-12-19, 사용자: j 쓰면 기존 픽→플레이스 경로가 바뀜): `record_drive` — 첫 R은 `last_station` hover 40 mm 안에서 `path_rec`(only_path) 시작, 두 번째 R은 TCP에서 가장 가까운 다른 스테이션 hover(40 mm, 같은 레일)로 `_finish_path_recording`, 기존 경로는 `.bak`, 스테이션 저장 안 함. 팁박스 place_27(SW4) → 디스크 pick_29(SW1, 어깨 뒤집힌 자세)는 mid끼리 166°라 이음 불가 → R로 녹화 필요(place_26 → pick_31도 175°).
- 시연 화면(2026-12-19, 사용자: 시연용으로 영상 위주 + 핵심 버튼만): `/demo` = 같은 `panel.html`에 `body.demo`(`DEMO` = pathname) — 헤더·왼쪽 패널 숨김, `#view`·`#rec`를 `#t-3d`로 옮김, RGB·뎁스 타일은 MJPEG(컬러|뎁스 나란히)를 `<img>` 둘로 반씩 잘라 표시(`fit`, 폭/높이>1.9면 둘 다), 숨은 `#cam`은 안 엶. 버튼: `d-run`→`cy-run` 클릭(확인창), cycle_stop/rail_stop/arm_stop urgent. 사이클은 `CYCLES`(panel.html, 둘: 96·24웰 / 팁박스·디스크) 토글(`cy-sel`·`d-sel`, localStorage `nero-cycle-sel`), 직접 입력 칸 없앰(2026-12-19 사용자). 사이클 추가·변경은 `CYCLES` 수정. 글꼴(사용자: 애플 홈페이지 느낌) = `--sans`: -apple-system/SF Pro → Pretendard Variable(jsdelivr CDN, 인터넷 없으면 Noto로 대체). 화면 글자 영어(`L(ko, en)`, 사용자 요청; 비상정지 띠·녹화 버튼도 demo에서만 영어). `gui_pc.py`가 `/demo` 경로 제공.
- 수직 진입(2026-12-18, 사용자: 24웰 픽 들어갈 때 사선 하강으로 충돌): `path_smooth.vertical_tail`(끝에서 거슬러 옆 6 mm 안·상승하는 구간, ≥15 mm) → `replay_transit`이 경로를 꼭짓점 k에서 자르고 끝 맞춤 목표 = `ik_near(q[k], hover p + h·up, hover R)`, 재생 뒤 `move_line`으로 hover까지 수직 직선(`replay_slow_v`, `_acc_kw`). 끝 이후 레일 이벤트 있으면 안 함. 롤백 `--no-vertical-entry`. 같이 `fit_ends`/`pose_warp` 가중치 `_hold_fade`: 랙 구간 안은 전체 이동, 밖 zone에서 페이드.
- 경로 시작점 트림(2026-12-11): `stations.trim_path_to_start(rail_now=)` — 지금 레일 위치로 녹화된 샘플만 후보(`rail_at_samples`, 레일 이동 중 샘플 제외). 예전엔 관절만 봐서 SW1의 pick_34가 SW4의 place_27 끝과 비슷해 경로 전체를 건너뜀.
- 한 태그에 스테이션 둘(`pick_30`·`place_30`, 2026-12-09): 숫자 키는 `_choose_station` — 현재 스테이션에서 녹화 경로 있는 쪽 > 현재 스테이션(재정렬) > 픽↔플레이스 반대 > 첫 번째 (예전엔 늘 첫 번째라 녹화 무시하고 옛 pick_30으로 직행).
- 그리퍼 `g` 반복(2026-12-08: 초당 ~20회, 480회 큐 → 계속 여닫음): 텔레옵 0.5 s 디바운스, `xl430_adapter._replace_pending`(대기 중 open/grip은 최신 1개), 패널 버튼 Enter/Space 무시·같은 키 0.4 s.
- 그리퍼 `g`(물체 폭 없음) 출력은 `xl430_adapter.CLOSE_PWM_PCT` = 7 %(사용자 지정 2026-12-05, 10 %는 셌음; 예전엔 이동 출력 그대로라 너무 셌음).
- `src/demo/plate_vision.py` — 투명 플레이트 림 검출(FastSAM 박스 프롬프트 + 림 평면 투영)로 픽 hover에서 XY/yaw 1회 보정. `--plate-model/--plate-pick-id/--plate-roi/--plate-rim-mm`, 키 `V`(원본 프레임 저장), `tools/plate_check.py`. `ultralytics`는 venv에 **아직 미설치**(torch 포함, 큼). 테스트 `tests/test_plate_vision.py`(unittest, 모델 불필요).
- 분산 비전(2026-12-05): `src/demo/vision_remote.py`(Jetson: raw 획득·전송, `RemoteCameraWorker`, DepthGuard용 로컬 점군), `vision_node.py` + `tools/vision_pc.py`(PC: depth 정렬·태그·FastSAM), `vision_link.py`(프로토콜·numpy 정렬). PC가 credit 줄 때 최신 1프레임만, 결과는 Jetson 시각/ID 그대로 반환. 데이터 없음은 `vision_d405.NoView`(빈 dict + reason) — "태그 안 보임"과 구분, 정렬/서보 하강은 NoView면 멈춤. 캘리브레이션 정본은 Jetson. `requirements-jetson.txt`/`requirements-pc*.txt`, `tools/env_check.sh`(읽기 전용), `tools/udev/`.
- `README.md` — 사용자용 상세 설명(한국어). 동작 바꾸면 해당 절도 같이 고침.

## 설계 원칙 (사용자 결정, 되돌리지 말 것)
- IMU 레벨링 기본은 **체크포인트 모드**(사용자 결정 2026-12-06; start.sh·패널 기본, 2026-12-08부터 체크포인트는 키 `L`만 — 자동 레벨링 없음). **사용자 결정 2026-12-08: IMU는 이동 중(퍽 운전 `--imu-loop`, 스테이션 간 경로 재생 `_transit_leveler` → `follow_joint_path(rot_corr=)` 미분 IK로 기울임)에만, 스테이션 도착부터 정렬·d·g·u(u 뒤 태그 재정렬)는 카메라 태그로만**(예전엔 정렬 뒤·d 직전에 IMU 체크포인트가 정렬을 틀었음). `_hold_p`는 자동 이동이 끝난 자리로 갱신(안 하면 이동 직후 루프가 풀려 d 전에 기울었음). 연속 루프는 `--imu-loop`. 연속 루프일 때 스테이션 복귀·태그 정렬·`d`·`g`·`u` 구간은 HELD (카메라 보정만), `u` 후 또는 hover에서 4 cm 벗어나면 자동 resume.
- 모델 기반 관절 보정(sag/backlash 피드포워드)은 **금지** — 2026-12-01에 시도 후 제거함. 수평이 안 맞으면 체크포인트(`TeleopConfig.imu_cp_*`)나 루프 이득을 조정.
- 토크 기반 충돌 감지 없음(cutoff 무용). DepthGuard는 depth가 없거나 0.5 s 넘게 오래되면 transit을 멈춤(조용히 건너뛰지 않음). 시작 시 IMU 재캘리브레이션 없음 — `i`로 저장한 기준을 그대로 씀.
- 스테이션 복귀는 가르친 hover로 바로 가서 정렬 (`--pre-back/--pre-up` 기본 0). 플레이스→픽도 저장 경로를 역순 재생, 가장 가까운 경로점부터 시작.
- 속도: `h`/`j` hover 상승, `d` 하강, `u` 상승 모두 10 mm/s. 퍽 선가속도 한계 0.8 m/s²(`--liquid`도 동일), 퍽을 놓으면 명령 속도가 즉시 0(감속 slew 없음). 레벨링 0.4 rad/s, IMU 보정 1.5°/s. 바꿀 땐 사용자 요청만.
- 관절 영점이 틀어지면 FK/IMU/카메라가 서로 어긋남 → 코드 의심 전에 AgileX 웹 UI로 영점 확인(2026-12-01 j4/j5 사례).

## 데이터 위생
- 드라이런·테스트는 반드시 `--setup <스크래치 사본>`으로 — 실제 `nero_setup.json`을 오염시키지 않기.
- 드라이런이 `src/data/logs/`에 남긴 로그는 삭제하고 `teleop_latest.log` 심링크를 마지막 실전 로그로 되돌림.
- 코드 삭제 전 백업은 `backup/`(git 제외). 큰 롤백은 tar.gz로.

## Git / GitHub
- 원격: https://github.com/jjsoh01/nero-teleop (public, `main`). `gh`는 `~/.local/bin/gh`(루트 없이 설치, 계정 jjsoh01).
- `sudo`는 이 세션에서 비밀번호를 못 받음 → 패키지는 유저 영역에 설치.
- 커밋은 사용자가 "올려/반영해"라고 할 때만. 메시지 영어, 끝에 `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.
