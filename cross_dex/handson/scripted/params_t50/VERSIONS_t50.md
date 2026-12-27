# t50 ASPIRE versions (DEV = author layouts e009201-e009210, p1 GPU3, PhysX, no rendering)

| version | hand | DEV x/10 | failure modes | change |
|---|---|---|---|---|
| v24 (baseline) | wuji2 | 5/10 | heading -78/-79 unreachable 2, palm 3 cm off at -30/-52 2, trigger short 1 | (before ASPIRE) |
| v25 (baseline) | sharpa | 7/10 | heading -78/-79 unreachable 2, trigger short 1 | (before ASPIRE) |
| skill: heading sweep (t50_skill r_up/r_down/r_sweep/r_off) | - | - | - | author e009205/208: palm rests on the bottle base end and sweeps it on the table, turning it +85-95 deg about the head; closed loop on the measured heading (lead 12 deg), stops at heading >= 5 deg or tipped; then the normal author grasp |
| v28/v29 sweep tests (iter45-48, layouts 5-8) | both | - | sweep turned the bottle the wrong way (palm offset X applied, path crossed the bottle) | sweep without X, 10 cm pre-up; wuji2 now turns -78/-79 to ~0 deg |
| v30 sweep fixed-pivot arc, lead 40 deg (iter50-52, layouts 5-8) | sharpa 2/4 | - | after the sweep: aim blow-up (bottle rides over the plant) 2 | bottle slides 16 cm under the Sharpa sweep |
| v31w = v24 + sweep for heading < -20 (target 10), gate_patience 6 (iter54+55) | wuji2 | 5/10 | swept layouts lifted fine but aim blow-up 4 (carry path crosses the plant: bottle pushed up 0.7-0.9 m), trigger short 1 | sweep also used to canonicalise -30/-52 |
| skill: plant detour (aim_clear_m) + sweep stall exit | - | - | - | if the straight carry passes the plant closer than min(22 cm, final distance - 2 cm), go first to the aim pose 12 cm back and 5 cm up; sweep stops when the heading stalls above -10 deg |
| **v32 (sharpa)** = v25 + sweep (< -60 deg, lead 25) + plant detour + stall exit (iter56) | sharpa | **8/10** | aim blow-up after sweep 1 (-78), trigger short 1 (-79) | - |
| v32w (wuji2) = v31w + plant detour (iter57+58) | wuji2 | 6/10 | aim blow-up after sweep 4 (palm leaves the command, bottle ends on the plant; swept bottle sits at x ~ -0.07, near the robot side) | - |
| skill: aim staging (stage_x_max) | - | - | - | bottle with x > -0.13 after lift is first carried to x = -0.2, then detour/aim |
| v32 UNSEEN-CHECK (iter59u, layouts e009211-220) | sharpa | UNSEEN 5/10 | aim blow-up 3, sweep wrong way at -160 (outside the sweep range) 1, no lift 1 | (check only, no tuning) |
| v33w aim staging (iter60+61) | wuji2 | 6/10 | swept layouts still blow up 4 | no change -> staging is not the cause |
| v34/v34w + return to the t0 palm pose after the sweep (iter62, layouts 5-8) | wuji2 1/4, sharpa 2/4 | - | wuji2: after the sweep the bottle sits 13 cm further from the robot (x -0.07): grasp with the elbow almost straight (j3 0.07), aim drives j1/j3/j6 to their limits -> palm leaves the command | - |
| v35 (sweep target 30) | sharpa | **8/10** (iter66) | -78 aim stall 1, -79 1 | wuji2 3/4 on layouts 5-8 unchanged |
| v36-v38w rigid sweep (palm turned about the bottle origin, ramp 0.6-1.2 deg/step) | wuji2 | - (layouts 5-8: 1/4) | first success on -78 (step 624), but the sweep is slow (-78 -> -24 in 200 steps) and the bottle still blows up at aim | 3 versions without a DEV gain -> approach changed: keep the sweep only for < -60 (to -40, like Sharpa) and fix the -30/-52 landing separately |
| v39w close variants (slow close, deeper press) on -30/-52 | wuji2 | 0/6 | the lying bottle yaws 26 deg under the closing fingers in every variant (index ends 3 cm below the lever) | - |
| skill: landing pre-rotation (G_rot_offset, heading-gated) + arm-escape re-plan (aim_escape_m) | - | - | - | testing |
| v40w landing pre-rotation on -30/-52 (variants 0.25/0.45 rad) | wuji2 | - | -52: 0.45 rad works (1/1); -30: palm hits the bottle on the descent | gate pre-rotation to heading < -45 |
| v41w yaw-drift regrasp (tol 12 deg) + arm-escape re-plan + sweep only < -60 to -40 | wuji2 | 6/10 | regrasp at 13 deg broke a good grasp 1; regrasp re-lands on a bad heading 2; off-target spray after regrasp 1 | -79 now succeeds (sweep 27 steps to -39) |
| **v42w** = v41w + regrasp tol 20 deg + pre-rotation 0.45 rad for heading < -45 | wuji2 | **8/10** | -78 (swept to -40, regrasp re-lands badly) 1, -30 (bottle yaws 26 deg under the closing fingers, re-grasp misses) 1 | - |

From here on, scores are "163 or less / 417 or less / all (median success length)" (official budget 417 steps; Wuji1 author: median 121, max 163).

| Version | Hand | Score | Failure modes | Next |
|---|---|---|---|---|
| recount v35 DEV / v32 unseen | sharpa | DEV 0/8/8 (220), unseen 11-20 0/4/5 (263) | unseen: heading 71-169/-160 outside DEV band; aim blow-up | layouts 11-20 become dev |
| recount v42w DEV / unseen 11-20 | wuji2 | DEV 0/7/8 (205), unseen 0/4/4 (230) | 463-step success; no lift at -41/-43; 71/169/-160 | - |
| v44 bidirectional sweep (CW above 66) + speed (lin 1.3 cm, rot 7, settle/aim early, lift 12) | both | wuji2 DEV 4/5/5 (139), 11-20 2/4/4 (162); sharpa DEV 1/3/3 (177) | faster close/lift broke presses (done, trig < 0.3) | split speed items |
| v45a/b/c speed ablation (lin 1.3 / aim early / settle+lift) | sharpa | a 0/3/3 of 7, b 0/3/3 of 5, c 0/1/1 of 2 | every speed item alone loses DEV layouts | keep v35 timing; aim carry speed only |
| v46 CW sweep with author e009212 head pose | both | 11-20 sharpa 0/2/2, wuji2 0/0/0 | CW pose (bottle frame) unreachable at 70-170: palm never touches | world-frame contact |
| v47 aim leave when palm still | sharpa | DEV 0/8/8 (222) | no change (carry, not the wait, is long) | - |
| v50 aim carry speed (a12, a12p3, a15g) | sharpa | a12 0/6/6 (232), a12p3 0/5/6, a15g 0/2/3 of 4 | aim carry is 4 mm/step: the track gate holds it (sharpa 2.5 cm steady offset) | - |
| v52 press while moving (hit >= 0.4) | sharpa | g 2/4/4 of 10 (DEV) | pressing on the way: trigger < 0.3 (done) on 4 | not used |
| heading > 62 direct grasp (layouts_hi: 10 author layouts 67-115 deg) | sharpa v35 / wuji2 v42w | sharpa 0/1/1, wuji2 0/3/3 | approach+descend time out: wrist j6 at its 1.05 limit, elbow straight | CW sweep needed |
| v51 near-end push (world-frame contact on the end nearer the arm, start palm orientation), CW above 62 to 50 | sharpa | hi 0/0/3 | contact at y 0.15 slides past the head; stuck 260 steps | - |
| v53 = v51 + contact y 0.10 + re-place after 30 steps without turn + r_down stop when blocked | sharpa | hi: 84->50 in 52 steps, 89->50 in 67 | bottle rolls on the way home (fingers hook the nozzle) | slide away before lifting |
| v54 = v53 + slide 4 cm away then lift 12 cm | sharpa | hi running | - | - |
| v54w/v57sw CW sweep for wuji2 (far pivot, centre pivot c50/c40, contact y06/y08, target 60/56, no home, aim yaw 30, no escape) | wuji2 | hi 0/0/0 in every variant | sweeps turn the bottle (19-35 steps) but push it 6-13 cm (CW: +9 cm left, CCW to -20: 13 cm away); afterwards the aim hits arm joint limits (escape re-plan, time out) | wuji2 keeps the direct grasp above 62 (hi 0/3/3 with v42w) |
| v57 = v35 + carry gate 0.05 + carry 1.2 cm/step + aim leave when still | sharpa / wuji2 | sharpa DEV 0/5/5 (247); wuji2 DEV 1/7/7 (182) | sharpa: fast carry turns the bottle in the hand, index slides off the lever | sharpa keeps v35 carry; wuji2 uses v57w |
| v59 = v54 + aim leave when still; v62 = v59 + leave aim when hit >= 0.6 for 4 steps | sharpa | hi v59 0/2/2 (384), v62 0/2/2 (374) | after a sweep the grasp starts at 180-250 and the carry takes 115-130 steps: 3 runs end just past 417 | - |
| wuji2 CCW sweep to -20/-28 below -40 (lo set) | wuji2 | t20 0/2/2 of 8 (361) | same push-away (bottle x -0.20 -> -0.07, elbow straight) then aim escape | - |
| NEW layouts 21-30 check (headings 24, -74, 83, -61, 38, 78, 99, 73, -38, -12) | sharpa v59 | 0/5/5 (232) | 83 no lift, 78/73 sprayed off target, 99/-61 aim time out | below goal 7/10 |
| NEW layouts 21-30 check | wuji2 v57w | 0/3/3 (217) | 83 press, -61 wait, 38/78 press done (trigger < 0.3), 99/-38 aim, 73 sprayed off target | below goal 7/10 |
| analysis: author 200 demos by heading bin | - | - | author palm-in-bottle grasp yaw follows heading at 0.69 deg/deg (corr 0.89), grasp point slides along the bottle (corr 0.80); we used one aggregate grasp; author elbow j3 ~1.2-1.3 in every bin, ours 0.07-0.3 | - |
| replay author TCP path (6 eps) | both | - | our arm follows author joints within 0.2 rad (pos err 1-4 cm) on 5/6 | follow author path |
| v63 = nearest-heading author grasp (any family, own ep excluded) + author approach path | both | hi: sharpa 0/1/1, grasp reached in 3/5 on author elbow branch | carry/press still ours | - |
| v64 = v63 + author carry path (plant frame) | both | hi 0/0/0 | grasp from palm_in_spray_lift misses (bottle not lifted) | use grasp-frame pose |
| v65 = v64 + author grasp-frame pose | both | hi: sharpa 0/0/0 of 7, wuji2 0/1/1 of 5 (204) | grasp holds now (lift 0.16-0.25) but press fails (trigger < 0.3) or not aimed: finger shapes tuned for the aggregate grasp | per-grasp finger/press tuning |
| v66 = v65 + index_align (shift palm so index tip lands on the lever point of good episodes) | both | hi: sharpa 0/0/0 of 7, wuji2 0/0/0 of 5 | press 60 steps without trigger (trig 0) | - |
| v67 = v59/v57w + author approach path only (own aggregate grasp at its end) | both | hi: sharpa 0/1/1 (215) of 7, wuji2 0/2/2 (178,187) of 7 | sharpa: bottle slides 2-3 cm along its axis during close -> index below lever | - |
| regression: v35 / v42w DEV 1-10 after code changes | sharpa / wuji2 | sharpa 0/7/7 (210) vs 0/8/8 before (2 eps differ: 232->x, 179->185), wuji2 0/6/6 (205) vs 0/7/8 | sim run-to-run variation; default behaviour unchanged | - |
| v69 = v67 + track_integral 0.15 + descend 60 | both | hi 0/1/1 sharpa, 0/0 wuji2 | aim timeouts | drop |
| new split: dev20 = idx 21-30 + 1,2,4,5,7,9,11,12,13,15 (headings -160..169 evenly); final = idx 150-159 (excluded from grasp sources) | - | - | - | - |
| v68 = v67 author path outside heading band [-35, 62] | both | dev20: sharpa 0/5/19 (231), wuji2 0/8/20 (217) | in-band without sweep: -38/-12 lost; out of band 0/12 sharpa, 2/12 wuji2 | heading-bin overrides |
| v70 = v59/v57w + heading_bins (out of [-35,62): author path, no sweep) | sharpa | dev20 (killed at 11): same as v68 | - | - |
| v71 = v70 + author BOTTLE carry path (plant frame, our in-hand grasp) | wuji2 | dev20 (killed at 8): 0/2 of 8 | out-of-band grasp misses (lift 0-0.02) | - |
| v72 = v71 + per-heading author grasp-frame pose + press_boost | both | ob8 (out-of-band dev): sharpa 0/0/7, wuji2 0/0/8 | grasps slip / bottle dropped, presses short | author grasp line dropped |
| v73 = v71 + G_offset_add y +2.5 cm in the bin + press_boost | sharpa | ob8: 0/2/2 (297,300) | 99/73 ok; 83/78/-61 press short, -74 sprayed while closing | hi bin only |
| v74 = v59/v57w; only heading >= 62: v73 override (author path + own grasp +2.5 cm + author bottle carry) | both | dev20 running | - | - |
| v74 dev20 result | sharpa | dev20 0/15/20 (233); 21-30 subset 7/10 (v59 5/10) | fails 83, 78 (grasp slip/no lift), -61 (bottle flung), -160/169 (sweep) | adopted (sharpa) |
| v74w dev20 | wuji2 | 0/7/20 (295) | lo -30..-78: yaw regrasp then empty second landing; hi: descend stops 3 cm high (reach) | - |
| v75w lo bin without G_rot / v77w G_rot below -25 | wuji2 | wlo7: 1/7, 1/7 | - | drop |
| v78w no yaw regrasp | wuji2 | wlo7: 2/7 | grasp holds but index lands 2 cm short in bottle z (tip z 0.013 vs 0.03-0.07) | shift landing |
| v79w/v80w close_follow in lo bin | wuji2 | wlo7: 2/7 | same z offset | drop |
| v81w / v82w lo bin: no yaw regrasp + G_offset_add z -0.03 / -0.018 | wuji2 | wlo7: 2/7 / 5/7 | - | adopt -0.018 |
| v83w hi bin track_integral 0.2 + descend 60 / v84w hi bin G_offset_add x +0.02 (lower target) | wuji2 | whi5: 1/5 / 2/5 | - | adopt v84w |
| v84w dev20 | wuji2 | dev20 1/14/20 (212.5) | fails 83, 38, 78, 73, -160, 169 | adopted (wuji2) |
| FINAL check NEW 10 (idx 150-159, headings -95, 52, 10, 13, -49, 7, 13, -124, -39, 44; excluded as grasp sources) | sharpa v74 / wuji2 v84w | sharpa 0/7/7 (241); wuji2 0/8/8 (182) | sharpa: -95 aim, -124 sweep, 44 sprayed off target; wuji2: 52 wait, -124 aim | goal >=7/10 reached for both hands |
| library move: crosshand/skills/demo_ref.py (wrap180, heading_deg, select_bin, nearest_episode, rot_angle_deg, path_in_frame, path_to_world); t50_skill uses it, t45 untouched | both | dev20 rescore: sharpa 0/15/20 (233) identical step by step; wuji2 1/13/20 (217) vs 1/14/20 (one layout, 71: 178 -> sprayed off target; sim run variance as in the v35 regression) | offline equivalence check of the helpers: max diff 4e-16 | committed |
| time: phase means of successes (final NEW / dev20) | sharpa v74 | approach 26-45, descend 18-22, close 23, lift 23, aim 107-128, wait 7-13, press 13-14 | sharpa aim is the long phase: steady 2.5 cm tracking offset vs gate 0.025 (advance every 6 steps) | - |
| time: same | wuji2 v84w | approach 36-45, descend 30-34, close 23, lift 23, aim 53-69, wait 1-5, press 14 | - | - |
| v85 = v74 + gate 0.035 / v86 = v74 + gate_patience 2 | sharpa | dev20 partial: v85 2/8 (vs 5/8), v86 4/7, no shorter (210-339) | faster carry loosens the index on the lever (as v57) | drop; sharpa keeps v74 |

## 짝 데모 방식 (2026-12-24, black1 GPU1 + CPU, 배치 100개 = 9100–9595 5 간격, 9160→9161 9365→9366 9420→9421 9580→9582)

| 버전 | 손 | 결과 | 내용 |
|---|---|---|---|
| f101 (skills/demo_follow.py) | wuji1 | 40/69 (중앙값 108) | 저자 명령을 같은 배치에서 그대로 따라 하기. 이후 Wuji1은 저자 데모를 그대로 쓰기로 해 중단 |
| f101 | sharpa | 1/10 | 손끝 IK로 옮긴 명령은 쥐기·당기기 실패 |
| w2replay | wuji2 | 94/100 | 받은 데이터 physx_wuji2_t50_100 action 재생. 9575는 427 step이라 다시 제작(paired r6, 279 step) |
| ptune a/b/c (t50_paired.py) | sharpa | MuJoCo 가설 8개 중 0~5 | 원본 설정 그대로는 검지 벌림 한계(0.42 rad)로 방아쇠에 못 닿고, 손끝 역기구학이 끝 마디를 뒤로 꺾고, 손목 부착부가 병과 겹침 → 검지 대기 높이 66 mm, 끝 마디 >= 0, 부착부 충돌 추가 |
| v110 = v74 쥐기 + 짝 데모 병 경로·분사 자세 (들기와 조준을 한 동작) | sharpa | 4/10 | 테이블에서 돌리다 놓침 |
| v112 = + 5 cm 먼저 들기 / v111 = + 화분에서 4 cm 뒤로 | sharpa | 5/7, 5/9 | 누르기 시작에 손 명령이 0.65 rad 튀어 병이 튕겨 나감 |
| v113 = v112 + 누르기를 쥐고 있던 손 모양에서 시작 | sharpa | 가운데 방향 약 70% | 채택 (가운데 방향) |
| v114 (느리게, 뒤로 2 cm) / v115 (물이 일부만 닿아도 누름) | sharpa | 실패 배치 2/6, 0/6 | 재시도용 |
| paired r0 / r2~ | sharpa | 진행 중 | 바깥 방향: 저자처럼 돌린 뒤 contact IK로 쥐기. r2부터 팔 도달 확인(arm_track)·분사 자세를 화분 둘레로 돌리기 |
| v114b | sharpa | 실패 배치 8/13 추가 | 가운데 방향 재시도 (느린 이동) |
| 저자처럼 돌리기(r40: -50~52도, r42/43: -30~40도까지) + 쥐기 v74 + 짝 데모 운반 | sharpa | 최종 100개 중 31개 | r40만으로 8/31. 쥐기 설정(then_list)을 바꿔 가며 재시도 |
| contact IK r2/r5 (팔 도달 확인, 저자 접근 경로) | sharpa | 최종 100개 중 9개 | 저자만큼만 돌리거나 돌리지 않음 (115~189 step) |
| v117 (이동 1.5배) | sharpa | 40/56 (중앙값 135.5) | 더 짧고 분사 자세·경로가 나빠지지 않은 16개만 교체 |

### 최종 (2026-12-24)
- 세 손 공통 배치 100개: 9100–9595 5 간격, 교체 9160→9161 9365→9366 9420→9421 9580→9582 (원본) + 9105→9101 9130→9134 9185→9186 9460→9454 (sharpa 28~33회 실패).
- wuji2: physx_wuji2_t50_100_final (원본 95 + 다시 만든 5), 18,853 프레임, 중앙값 171.5. sharpa: physx_sharpa_t50_100_final, 19,984 프레임, 중앙값 159 (저자 116.5).
- sharpa는 배치마다 여러 번 시도해 성공한 것을 고른 결과 (시도 중앙값 3, 최대 26). 저자보다 5도 넘게 더 돌린 배치 16개, 분사 자세를 화분 둘레로 돌린 배치 0개.
- 선택·데이터셋 만들기: scripted/t50_final/, scripted/t50_to_lerobot.py. 영상: crosshand/render/.
