# Kosha: a DIY two-arm mobile base for real-world navigation data

Design spec, 2026-12-14. Prices are retailer and distributor listings from late 2026: re-check them before ordering.
**MEASURED** marks a figure from the Isaac Lab 3.0 model on this branch (`scripts/kosha_*.py`); everything else
is a datasheet figure, a calculation shown in place, or an estimate marked as one. The code cites these sections
(`§5.2`) for every number it takes from here.

Kosha is built from parts: two hub motors, a 4040 aluminium frame, a 24 V LiFePO4 pack, a sensor head on a mast,
two AgileX PiPER-X arms and a Jetson AGX Thor. No off-the-shelf AMR base.

```
            side view (x forward)                          top view (x up the page)
                                                                     front
     1.445 ─ ▣ Gemini 335L, 25° down                           ┌───────────────────┐  0.32
     1.42  ═══════ head plate                                  │ ○             ○  │  casters ±0.26
     1.384    ◖ Mid-360, upside down                           │   ┌──┐     ┌──┐  │
            ║ post                                             │   │L │     │R │  │  arm bases x 0, y ±0.20
     1.25   ║                                                  ██  └──┘  ▪  └──┘  ██ drive wheels y ±0.25, x 0
            ║ mast (4040)                                      │         mast     │
     0.70  ═╬═══ shoulder plate, two arms upright              │   ┌──────────┐   │
            ║╲ brace                                           │   │ battery  │   │
     0.405 ┌╨──────────────┐ upper deck                        │ ○ └──────────┘ ○ │
           │ batt  pwr  Thor│ electronics bay                  └───────────────────┘ -0.32
     0.14  └─○──────█─────○─┘ lower deck = ground clearance        0.42 frame, 0.55 over the wheels
           caster  wheel  caster   (wheel axle at x = 0)
```

## §1 Requirements

| | requirement | why |
|---|---|---|
| R1 | Record indoor navigation data: 360° lidar + IMU, forward RGB-D, 360° RGB, wheel odometry, chassis IMU, the operator's command, all time-stamped and calibrated | what SCAND, GND, CODa and MuSoHu log (§2.2) |
| R2 | Carry two 6-DOF arms (PiPER-X class, 4.5 kg each, 1.5 kg payload) for mobile manipulation | the brief |
| R3 | Jetson AGX Thor onboard | the brief |
| R4 | Fit a 0.6 m aisle and any door; turn in place | Mobile ALOHA's 0.9 m footprint blocked paths (§2.1) |
| R5 | Teleop at 0.8 m/s, cap 1.2 m/s (walking pace) | nav data at human speeds |
| R6 | Climb 1:12 ramps (4.8°) at rated torque with margin; cross 20 mm thresholds | buildings |
| R7 | ≥ 3 h of recording per charge | a session |
| R8 | Build it ourselves from parts; low cost | the brief |

## §2 Reference designs and lessons

### §2.1 Mobile manipulators

| build | base | power | compute | sensors | arms, mount | cost | what went wrong |
|---|---|---|---|---|---|---|---|
| [TidyBot++](https://arxiv.org/html/2412.10447v1) | holonomic, 4 powered casters (Kraken X60, CAN) | 2× 12 V lead-acid + 768 Wh station | NUC-class | 1 base camera, wrist camera | one arm, deck at 0.375 m | base $5.2–6.3k ([BOM](https://tidybot2.github.io/docs/bom)) | can't be pushed unpowered |
| [YOR](https://arxiv.org/html/2602.11150v1) | 4× MAXSwerve | 24 V | Raspberry Pi 5 | ZED 2i head (VIO), iPhones on grippers | 2× PiPER tilted 45° on a standing-desk column, 0.60–1.24 m | $9,207 | odometry drifted when the head camera was blocked |
| [Pixel](https://arxiv.org/html/2611.03648) | 4× MK4n swerve, 430 mm lift | 48 V 25 Ah LFP + 288 Wh AC unit | GPU laptop | Mid-360 on the base, D435 head, 3 global-shutter Arducams | 2× NERO | < $15k | wheels must align before moving |
| [AhaRobot](https://arxiv.org/html/2503.10070v1) | diff-drive, ODrive | 24 V LiPo + 1 kWh station | Mini-ITX + RTX 4060 | head pan-tilt + 2 wrist cameras | 2 arms | ~$1k w/o compute | 64 CPR encoders: velocity spikes in the data |
| [XLeRobot Pro](https://arxiv.org/html/2603.09051) | 3 omni wheels on a cart | 288 Wh station | Orin Nano Super | D435 on a neck | SO-101 | $1,202 | one shared 12 V bus sagged to 0.3 V and crashed; Thor over their power budget |
| [Mobile ALOHA](https://arxiv.org/html/2401.02117) (off the shelf) | AgileX Tracer, diff-drive | 1.26 kWh, 14 kg, counterweight | laptop RTX 3070 Ti | 3× Logitech C922x | 2 arms, fixed height | $31.8k | couldn't read the Tracer's encoders; replayed base commands drifted > 10 cm per turn; 90×135 cm too wide |
| [I2RT FLOW](https://i2rt.com/products/flow-holonomic-base) (off the shelf) | powered casters | not included | Raspberry Pi | — | YAM | $4,999 base; LinearBot from $18,999 | — |
| [Galaxea R1 / BRS](https://arxiv.org/html/2503.05652v2) (off the shelf) | 3 steered wheels | 48 V 1.68 kWh | Orin | ZED 2, 5 chassis cameras, Mid-360 | torso | — | added a T265 for 200 Hz base velocity |

No published build combines PiPER-X or YAM arms, a home-built base and Jetson Thor.

### §2.2 Navigation data rigs

| dataset | platform | lidar | cameras | IMU, odometry | what it teaches |
|---|---|---|---|---|---|
| [SCAND](https://ar5iv.labs.arxiv.org/html/2203.15041) | Jackal, Spot | VLP-16, 10 Hz | Kinect 20 Hz, stereo | 16 Hz IMU, 30 Hz wheel odometry | the action is the joystick v/ω; save the sensor transforms |
| [GND](https://arxiv.org/html/2409.14262v3) | 2× Jackal, 11 h | VLP-16 / OS1-32 | ZED2 + Ricoh Theta 360° | 355 Hz IMU, F9P GPS, wheels | 360° camera; maps from LIO-SAM/FAST-LIO |
| [CODa](https://arxiv.org/html/2309.13549v2) | Husky | OS1-128 | 2 global-shutter cameras triggered by the lidar | VN-310 GNSS/INS | hardware sync; a calibration log per sequence |
| [MuSoHu](https://ar5iv.labs.arxiv.org/html/2303.14880) | helmet | VLP-16 on top | ZED 2, 360° camera | ZED VIO | a lidar too high sees a different world from a robot |
| [TartanDrive 2](https://arxiv.org/html/2402.01913) | ATV | 2× VLP-32 + Mid-70 tilted down | stereo | GNSS/INS, wheel rpm, shock travel | a down-tilted lidar for the near ground |
| [FrodoBots-2k](https://huggingface.co/datasets/frodobots/FrodoBots-2K) | sidewalk robots, 2,000 h | — | front + rear | 1 Hz GPS | cheap scale, poor rates |
| [EgoWalk](https://arxiv.org/html/2505.21282v1) | chest ZED | — | ZED 30 fps | VIO | VIO fails in low light |

### §2.3 Lessons, and what Kosha does about each

| lesson | Kosha |
|---|---|
| Motor transients crash compute on a shared bus (XLeRobot Pro) | three separate regulated 24 V rails, drive on the raw pack behind a contactor (§6.2) |
| Bought bases hide their encoders (Mobile ALOHA); coarse encoders give noisy velocity (AhaRobot) | hub motors with 4096-line encoders read by our own driver at ≥ 50 Hz, raw counts logged (§5.2, §11) |
| Nav models train on v/ω (SCAND, GND) | differential drive; the command and the odometry both logged (§5, §11) |
| Camera-only odometry fails when blocked or dark (YOR, EgoWalk) | lidar + its IMU for LIO, fused with wheels and a chassis IMU (§7) |
| Global shutter; sync or at least two stamps per message (Pixel, CODa) | global-shutter cameras; PTP to the lidar; header and arrival stamps kept (§7.8) |
| Heavy parts low and at the rear (Mobile ALOHA, TidyBot++, YOR) | battery low across the rear (§9) |
| Calibration with every run (SCAND, CODa) | `/tf_static` in every bag plus a calibration YAML (§11) |
| Doorway width (Mobile ALOHA) | 0.55 m wide (§5.1) |
| Four rigid supports lift a drive wheel on uneven floors (the xplus branch of this repo: a caster lifted the drive wheels at the foot of a ramp) | sprung drive wheels with a set preload (§5.3) |
| A front-axle base swings its rear 0.7 m in a turn and tips nose-first; a 2D lidar at 15 cm sees ramps as walls and is blind at the sides (a previous diff-drive robot's Nav2 tuning) | drive axle at the centre (turns in its own footprint); a 3D lidar high on the mast (§5.1, §7.2) |

## §3 Arms

| | **PiPER-X (chosen)** | PiPER (fallback) | I2RT YAM |
|---|---|---|---|
| DOF, reach, payload | 6, 669.6 mm, 1.5 kg | 6, 626 mm, 1.5 kg | 6, 750 mm, 2 kg |
| weight | 4.5 kg | 4.2 kg | 5.02 kg with gripper |
| supply | 24 V; ≤ 120 W peak, ≤ 40 W average | same | 24 V; draw not published |
| bus | CAN 1 Mbit/s, USB-CAN adapter in the box | same | CAN 1 Mbit/s, one CANable per arm |
| mount | 70×70 mm, 4× M5 | 70×70 mm, 4× M5 | not published |
| ROS 2 Jazzy | `agx_arm_ros` (`arm_type: piper_x`), MoveIt 2 | same driver | none official (Python SDK) |
| models | URDF `agx_arm_urdf`, MJCF `agx_arm_sim` | same | URDF, MJCF |
| price | $1,999 list, **sold out**; $4,250 from a distributor | $1,999 list; $3,500 distributor | $2,999 |

Sources: [PiPER-X](https://www.roboticscenter.ai/store/product/agilex-piper-x),
[PiPER](https://westonrobot.github.io/docs-legacy/robot_user_guide/agilex/piper.html),
[AgileX store](https://global.agilex.ai/collections/all), [YAM](https://i2rt.com/products/yam-6-dof-arm),
[YAM docs](https://doc.i2rt.com/products/yam), [agx_arm_ros](https://github.com/agilexrobotics/agx_arm_ros),
[agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf).

- **PiPER-X:** the same price as PiPER at list, 40 mm more reach, and a Jazzy driver. YAM costs $1,000 more per arm
  and has no ROS 2 driver.
- **PiPER is the drop-in fallback** while PiPER-X is sold out: same bolt pattern, supply, bus and driver.
- **Gripper:** AgileX's gripper, 100 mm stroke in its URDF, rated 40 N. In the URDF a virtual `gripper` joint drives
  `gripper_joint1/2` through `<mimic>`; Isaac's importer drops mimics, so the sim drives both fingers.
- **Driver caveat:** `agx_arm_ros` is a plain node with JointState topics, not a ros2_control hardware interface.
  Teleop on the real robot needs a small bridge from MoveIt Servo's `JointTrajectory` to its `/control/move_j`.
- **The wrist (from the URDF):** PiPER-X's J4 pitches parallel to J2/J3 with a 74.7 mm offset to J5 (a UR-style
  wrist); AgileX's page says "spherical wrist". The URDF is what the sim uses.

## §4 Compute

**Jetson AGX Thor developer kit**, $5,499 since NVIDIA's July 2026 price rise (was $3,499)
([NVIDIA FAQ](https://developer.nvidia.com/embedded/faq),
[CNX](https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/)).

- T5000: 14-core Neoverse-V3AE, 128 GB LPDDR5X, 2070 FP4 TFLOPS sparse, **40–130 W**
  ([NVIDIA](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)).
- Power in: Micro-Fit DC **9–28 V, ≤ 8 A**, or two USB-C PD 140 W
  ([user guide](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/hardware_layout.html)). A full 8S
  LiFePO4 pack is 29.2 V, above 28 V, so Thor runs from a regulated 24 V rail (§6.2).
- I/O: 2× USB-A 3.2 Gen2, 2× USB-C 5 Gbps, one 5GbE RJ45, one QSFP28, a CAN header. **No CSI or GMSL**: cameras
  must be USB or Ethernet
  ([Stereolabs](https://support.stereolabs.com/hc/en-us/articles/36125536933015-Can-I-use-the-ZED-X-GMSL2-cameras-with-the-NVIDIA-Jetson-AGX-Thor-development-kit)).
- Software: JetPack 7.2.2 (Ubuntu 24.04), ROS 2 Jazzy from apt. **Stay on Isaac ROS 4.6**: 5.0 moved to ROS 2
  Lyrical ([releases](https://nvidia-isaac-ros.github.io/releases/index.html)).
- Storage: a 2 TB NVMe. The data rate (§11.2) is ~30–45 MB/s, ~110–160 GB per hour: 12–18 h per drive.
- **Cheaper:** the AGX Orin 64GB developer kit ($3,499) runs the same Jazzy stack for recording and LIO. The T4000
  module ($2,999 at 1k units) has no NVIDIA developer kit.

## §5 Chassis and drive

### §5.1 Layout

All coordinates are in `base_link`: on the floor under the midpoint of the drive axle, x forward, y left, z up.

| part | where | |
|---|---|---|
| frame | 4040 extrusion, 0.64 × 0.42 m outer; 5 mm aluminium lower deck at z 0.140–0.145; four 4040 posts; 3 mm upper deck at 0.405 | the bay holds the battery, power and Thor |
| drive wheels | ZLTECH 8" hub motors, axle at x = 0, tread y = ±0.25 (track 0.50 m) | **0.55 m wide** over the tyres |
| casters | four 4" × 2" polyurethane swivel casters, swivel axes at x ±0.26, y ±0.15 | bolted under the lower deck; ground clearance **0.140 m** |
| mast | 4040 at x = −0.10, from the lower frame to 1.25 m, two diagonal braces to the rear frame | |
| head | 20 × 20 post to a head plate at 1.42 m, plate x −0.13…+0.09 | §7 |
| arms | shoulder plate on the mast, top face 0.70 m (0.60–1.00), arm bases at x 0, y ±0.20 | §8 |

- **Why differential drive:** v/ω is what navigation datasets log and nav models learn. It is the cheapest drive with
  exact odometry (two encoders, no steering to align). Swerve (TidyBot++, YOR, Pixel) costs 4× the motors and needs
  alignment logic; mecanum wheels vibrate and slip, which ruins odometry.
- **Why the axle at the centre:** the robot turns about its own middle, so it sweeps a 0.42 m radius circle instead of
  swinging its rear; braking loads go to casters on both ends, so it does not tip nose-first.
- **Why 4" casters:** a caster climbs a step only if pushed by ~tan(acos((r−h)/r)) times its load. For a 20 mm
  threshold a 4" (50.8 mm radius) caster needs 1.31× its load, a 2" caster could not climb it.

### §5.2 Motors, driver and sizing

**2× ZLTECH ZLLG80-ASM250-4096** 8" hub servo motors: 24 V, 6 N·m rated, 18 N·m peak, 160 rpm rated, 205 rpm max,
198 mm tyre, 4096-line encoder ([aifitlab](https://aifitlab.com/products/zhongling-zllg80-asm250-4096-v2-02-motor)).
**1× ZLAC8015D** dual driver: 24–48 V, 15 A continuous / 30 A peak per channel, CANopen (500 kbit/s default) and
RS485 ([manual](https://fabacademy.org/2025/labs/rwanda/students/reginald-itiseng/Final_Project/motor%20driver%20data%20sheets/ZLAC8015D_help.pdf)).
On CAN to Thor; a ros2_control interface exists in [zlac_ros2](https://github.com/JosefGst/zlac_ros2).

With r = 0.099 m and the robot at 58.4 kg (§9), 61.4 kg with 1.5 kg in each hand:

| | calculation | result |
|---|---|---|
| top speed | 205 rpm × 2π × 0.099 / 60 | 2.13 m/s (1.66 at rated rpm) |
| software cap / teleop | | **1.2 m/s / 0.8 m/s** |
| thrust at rated torque | 2 × 6 / 0.099 | 121 N |
| steepest climb at rated torque, Crr 0.02 | sin θ = (121 − 0.02 W) / W, W = 61.4 × 9.81 | **10.4°** (11.0° empty) |
| thrust at peak torque | 2 × 18 / 0.099 | 364 N: traction-limited (§5.3) |
| acceleration at rated torque | 121 / 58.4 | 2.1 m/s²; commanded 0.5 |
| encoder | 2π × 0.099 / 4096 | 0.15 mm per count. At 50 Hz and 0.1 m/s, 13 counts a sample (AhaRobot's 64 CPR gave 0.2) |

"4096 lines" may mean 16,384 counts per rev after quadrature; the sim and this table take the coarser reading.

### §5.3 Suspension: sprung drive wheels on rigid casters

Six supports on a rigid frame are statically indeterminate: on a real floor one caster or the other lifts a drive
wheel, which then spins at zero traction. The xplus branch measured exactly that at the foot of a ramp. Kosha
puts each hub motor on a **trailing arm with a coil-over**, and keeps the four casters rigid. The drive wheels then
press on the floor with the springs' force, whatever the floor does, and the casters carry the rest.

| | value | |
|---|---|---|
| wheel rate | 5,000 N/m at the wheel | e.g. a 20 N/mm coil-over at a 0.5 motion ratio |
| preload at ride height | 150 N per wheel (30 mm pre-compression) | |
| travel | 25 mm droop, 20 mm bump | |
| floor load per drive wheel | 150 N + wheel and arm (5.1 kg) = **200 N**; 400 of 573 N on the drive wheels | traction 0.75 × 400 = 300 N > the 121 N rated thrust |
| over a 10 mm bump under one caster | the axle drops ≲ 5 mm: load −25 N | still 175 N |
| damping | ζ ≈ 0.3 on the 5.1 kg unsprung mass, 90 N·s/m | the coil-over's damper |

The sim models each trailing arm as a vertical slide with a PD drive whose target sits 30 mm below the floor.

### §5.4 Checks in the sim (`scripts/kosha_base_check.py`)

| check | target | **MEASURED** |
|---|---|---|
| mass in PhysX | 58.42 kg (§9) | **58.42 kg** |
| floor load per drive wheel at rest | 200 N ± 10% | **200 / 200 N**; the casters carry 174 of 573 N (70% on the drive wheels) |
| flat, rated torque | 1.2 m/s cap ± 3% | **1.200 m/s** (116 rpm) |
| 6° ramp, rated torque | climbs | **climbs**; nose up 7.2° at most (+1.2° over the ramp) |
| 10° ramp, rated torque | climbs | **climbs**, nose up 14.7° (+4.7°): the front casters lift off; 157 N per wheel at the top |
| 10 mm / 20 mm threshold, peak torque | crosses | **crosses both** |
| CoM inside the support polygon, stowed | ≥ 5 cm | **21.2 cm** |
| … ready, empty / + 1.5 kg in each hand | ≥ 5 cm | **22.2 / 22.6 cm** |
| … both arms reaching 0.60 m forward, + 1.5 kg each | ≥ 5 cm | **22.6 cm** |
| … left arm 0.60 m out to the side + 1.5 kg, right stowed | ≥ 5 cm | **18.5 cm** |
| braking from 1.2 m/s at 2 m/s² | pitch ≤ 1.5°, stops in ≤ v²/2a + 0.1 m | **0.37 m** (ideal 0.36), pitch 0.00° |
| spin in place at 1 rad/s: effective track | within 1% of the 0.530 m the odometry uses | **0.5296 m** (+5.9% over the 0.50 m tread) |
| wheel odometry round a 4 m square at 0.8 m/s, calibrated track | ≤ 2% of distance, ≤ 3° | **15.3 cm (0.96%/m), 2.2°**; with the 0.50 m tread 85 cm and 13.7° |

- PhysX has no rolling resistance, so its climb limit is the torque's own; the 10° figure in §5.2 includes Crr 0.02.
- On the 10° ramp the hub motors' reaction torque lifts the nose: the robot climbs on its drive wheels and rear
  casters, and reaches the top with 157 N still on each drive wheel. At 14.7° of pitch the CoM (0.36 m up) sits
  ~0.09 m further back over the rear casters than on the flat (calculated), ~0.12 m inside them. A real trailing
  arm's anti-squat geometry and the coil-over's damping change this; check it on the first real ramp (§12).
- The tip margins are wide because the arms are light (4.85 kg each) against a 58 kg base with its battery low at
  the rear. The side reach is the tightest case.
- The odometry needs the *effective* track: the sim's rigid tyres scrub when they pivot (§11.3).

## §6 Battery and power

### §6.1 Battery

**24 V (8S) LiFePO4, 50 Ah, 1.28 kWh**, ~11 kg, across the rear of the bay as the counterweight.
- 24 V rather than 48 V: the ZLAC8015D, the arms (24 V), the Mid-360 (9–27 V) and Thor's regulated input all sit on
  one 24 V system; one converter type serves every rail.
- **BMS ≥ 60 A continuous, ≥ 100 A for 5 s.** Many retail 24 V 50 Ah packs ship with a 30–50 A BMS (the VEVOR one
  is 30 A); check before buying, or build an 8S pack on a JBD 100 A BMS.
- **Victron SmartShunt 500 A** for state of charge over VE.Direct (the retail packs only report over Bluetooth).
- Charging: a 29.2 V 10 A LiFePO4 charger through an Anderson SB50 on the rear; ~5 h from empty.

### §6.2 Power tree

```
 battery 20–29.2 V ── ANL 80 A ── SmartShunt ── key switch ─┬─ precharge 50 Ω / 10 W ─┐
                                                            └─ contactor SW80 (NO) ───┴── 30 A ── ZLAC8015D ── hub motors
                                                            │       coil ← e-stop chain (NC) via 1 s time-delay relay
                                                            ├─ 10 A ── DDR-240B-24 ─ 24 V 10 A ─ Thor, Mid-360, USB hub, router
                                                            ├─ 10 A ── DDR-240B-24 ─ 24 V 10 A ─ left PiPER-X
                                                            └─ 10 A ── DDR-240B-24 ─ 24 V 10 A ─ right PiPER-X
```

- **Three regulated rails** (Mean Well DDR-240B-24, 16.8–33.6 V in, 24 V 10 A out,
  [$101](https://bravoelectro.com/ddr-240b-24.html)): Thor and the sensors on one, each arm on its own. Motor
  transients never reach the compute, and a stalled arm cannot brown out the other.
- **The drive runs on the raw pack** behind a contactor
  ([Albright SW80, $55](https://liftsplus.com/products/contactor-24v-al-sw80-24)), with a precharge resistor across it
  so the driver's capacitors don't arc it closed ([Avnet](https://www.avnet.com/americas/resources/article/power-and-protection-systems-for-autonomous-mobile-robots/)).

### §6.3 Budget

| load | average W | peak W |
|---|---|---|
| Jetson AGX Thor | 60 | 130 |
| Mid-360 | 6.5 | 14 |
| Gemini 335L, 3 USB cameras, MTi-3, USB hub, router, NVMe | 20 | 30 |
| two PiPER-X | 80 | 240 |
| drive (stop-and-go at ≤ 0.8 m/s, a session average; estimate) | 50 | 1,440 (2 × 30 A × 24 V) |
| converter losses (~8%) | 15 | |
| **total** | **~230** | **~1,850 (77 A)** |

Usable energy 1.28 kWh × 0.9 = 1.15 kWh: **~5 h at 230 W, 3.8 h at a conservative 300 W** (R7).

### §6.4 Safety

- **E-stop:** two Schneider XB5AS8442 mushrooms (top deck and operator side,
  [€25](https://www.buerklin.com/en/p/schneider-electric/emergency-stop/xb5as8442/05P3304)) in one NC chain. It is a
  **controlled stop** (IEC 60204-1 category 1): the chain also goes to a Thor GPIO and the ZLAC's enable input, the
  driver ramps the wheels down at 2 m/s² (§5.4 checks this), and a 1 s time-delay relay then drops the contactor. The
  hub motors have no brakes: cutting their power at speed would let the robot coast.
- Compute stays powered on e-stop, so the bag is closed cleanly.
- **The arms keep power on e-stop** and are stopped by software (PiPER-X has no published brakes: unpowered, they fall
  onto whatever they hold). Open item §12.
- Fuses: ANL 80 A main, 30 A on the drive, 10 A on each converter. Key switch for storage.

## §7 Sensors

### §7.1 The sensor head

Lidar and cameras share **one rigid head plate at the top of the mast**, 1.42 m up.
- One calibration covers them all, and it travels: the head can move to another rig as a unit.
- Nothing on the robot rises above it, so the lidar's view of the room is unblocked except by its own post.
- 1.4 m is close to a standing person's eye line, which suits nav data meant for robots of that height.

### §7.2 Lidar: Livox Mid-360, upside down under the plate

[Mid-360](https://www.livoxtech.com/mid-360/specs): 360° × −7°…+52°, 40 m at 10% reflectivity, 0.1 m blind zone,
200k points/s, built-in ICM-40609 IMU, 100BASE-TX, PTPv2, 9–27 V, 6.5 W, $979.

- **Mounted upside down** its field becomes −52°…+7°: it looks at the floor and the room, not the ceiling.
  - At z = 1.384 m it sees the floor from **1.08 m** out all round (1.384 / tan 52°), a 0.3 m obstacle from 0.85 m,
    a table top from 0.50 m. Upright at the same height it would see the floor only from 11 m.
  - The base, the shoulder plate and the stowed arms sit under the cone (steeper than 52° from the lidar), so they
    never show up in the scan. That is why the shoulder plate defaults to 0.70 m: at 0.78 m the stowed elbows rose
    into the cone behind the shoulders (§7.10).
  - It hangs at the plate's front edge, x = 0.05, so the post 0.14 m behind it blocks only a ~8° sector at the rear;
    the rear camera covers it. A box self-filter removes those returns (2.7% of the rays, measured).
- **Its IMU** feeds LIO (FAST-LIO2 or similar) for a ground-truth trajectory.
- Why the Mid-360: the cheapest 360° 3D lidar with a non-repetitive pattern dense enough for LIO, PTP, and a Jazzy
  driver (`livox_ros_driver2`). Pixel and Galaxea use it. Cheaper: Unitree L2 ($419, 64k pts/s, 0.05 m blind zone).

### §7.3 Front RGB-D: Orbbec Gemini 335L on the plate's front edge, 25° down

[Gemini 335L](https://store.orbbec.com/products/gemini-335l): global-shutter stereo depth and RGB, depth 90° × 65°,
USB 3, $359. OrbbecSDK_v2 lists Jetson Thor as tested; OrbbecSDK_ROS2 supports Jazzy.
- At z = 1.445 m pitched 25° down, its view spans 57.5° below the horizon to 7.5° above: the floor from **0.92 m**
  ahead of the camera (1.0 m from the axle), to the horizon. That is the forward image nav models use, and it fills most of the lidar's near blind zone in
  front.
- The **335Le** (GigE PoE with PTP, $386) is the upgrade if USB timing proves too loose.

### §7.4 Side and rear: three global-shutter USB cameras

Arducam OV9782 1 MP global-shutter colour UVC cameras (~$95), on the plate's left, right and rear edges, 15° down.
- With the front camera they give a 360° image ring, as GND's 360° camera and CODa's stereo pair do.
- The stock lens is 70°: four 70–90° cameras leave ~15° gaps on the diagonals. The sim uses 100° horizontal lenses;
  buy the widest M12 lens Arducam offers for this board (open item §12).

### §7.5 Chassis IMU: Xsens MTi-3 at the axle midpoint

[MTi-3](https://www.xsens.com/sensor-modules/xsens-mti-3-ahrs): 6 °/h gyro bias stability, 0.003 °/s/√Hz, dev kit
$417. On the lower deck **directly above the midpoint of the drive axle**, the turning centre: there it sees the
base's yaw rate with no centripetal term, and the chassis tilt on ramps for the EKF (wheels + IMU) and for tilting
the scan. The Mid-360's own IMU sits 1.38 m up, where mast sway adds noise.

### §7.6 Wheel encoders

From the hub motors through the ZLAC8015D over CAN, polled at ≥ 50 Hz. Raw counts are logged with the odometry
computed from them (§11).

### §7.7 Placement

| frame | x, y, z [m] | roll, pitch, yaw [°] | sensor |
|---|---|---|---|
| `lidar_link` | 0.050, 0, 1.384 | 180, 0, 0 | Mid-360, upside down |
| `cam_front_link` | 0.085, 0, 1.445 | 0, 25, 0 | Gemini 335L |
| `cam_left_link` | −0.020, 0.075, 1.445 | 0, 15, 90 | OV9782 |
| `cam_right_link` | −0.020, −0.075, 1.445 | 0, 15, −90 | OV9782 |
| `cam_rear_link` | −0.135, 0, 1.445 | 0, 15, 180 | OV9782 |
| `imu_link` | 0, 0, 0.150 | 0, 0, 0 | MTi-3 |

Camera frames look along +x with +z up (positive pitch is down); the recorder adds ROS optical frames.

### §7.8 Time sync and calibration

- Thor is the PTP grandmaster for the Mid-360 on its RJ45. Check hardware timestamping with `ethtool -T` on
  JetPack 7.2: one report shows MGBE packet reordering with it on
  ([forum](https://forums.developer.nvidia.com/t/agx-thor-jetpack-7-2-1-mgbe-10gbe-tx-packet-reordering/388914)).
- USB cameras are stamped by their drivers on Thor's clock. Every message also gets its **arrival time**, as Pixel
  does, so the offset of each stream can be measured afterwards.
- Calibration: camera intrinsics (Kalibr), camera–lidar extrinsics (target-based), lidar–IMU (LI-Init), wheel radius
  and effective track by driving a measured square. The results go in a YAML next to every bag and in `/tf_static`.

### §7.9 Later

- RTK GNSS ([ZED-F9P](https://www.sparkfun.com/sparkfun-gps-rtk2-board-zed-f9p-qwiic-gps-15136.html), $260) on the
  head for outdoor runs.
- Two D405 wrist cameras ($325 each) for manipulation data.
- A $80 2D lidar (RPLIDAR C1) at bumper height for a protective field near the base.

### §7.10 Checks in the sim (`scripts/kosha_sensor_check.py`)

Static ray patterns stand in for each sensor: the lidar's 20,000 rays of one frame, and every 4th pixel of each
camera. A ray "hits the robot" if its first hit is a Kosha link; the floor is the nearest floor hit per 10° sector.

| check | target | **MEASURED** |
|---|---|---|
| lidar rays that hit the robot, arms stowed | ≤ 3% (the post's wedge is 2.3% by itself) | **2.81%**: the post and head 2.69%, the arms 0.12% |
| lidar rays that hit the robot, arms ready | report | 3.82%: the upper arms rise into the cone behind the shoulders |
| floor seen by the lidar from, outside the rear ±15° | ≤ 1.15 m (1.08 m by geometry) | **1.04–1.13 m**; behind the post 1.03–1.05 m (rear camera) |
| floor seen by any sensor, straight ahead | ≤ 1.05 m (the front camera's lowest ray) | **1.03 m**; 1.10 m within ±30°; 1.03–1.13 m all round |
| front RGB-D pixels on the robot | report | 0.0% stowed, 0.0% ready: the camera does not see the hands |

The checks moved two parts before they passed: the shoulder plate came down from 0.78 m to 0.70 m (the stowed
elbows took 4.0% of the lidar's rays, and pushed its floor ring out to 1.25 m), and the lidar moved from x = 0.02 to
0.05 m on the plate (the post took 3.15%). `build/kosha_coverage.png` maps each sensor's floor points.

The front camera not seeing the hands at the ready pose is a finding for manipulation data: it needs the phase-2
wrist cameras (§7.9), or a second head camera pitched further down.

## §8 Arm mount

### §8.1 The shoulder plate

- A 6 mm aluminium plate, 0.54 × 0.16 m, cantilevered from the front of the mast on two T-slot clamp blocks and a
  gusset. Its height slides on the mast by hand: **0.60–1.00 m** (top face), 0.70 m by default.
  - At 0.70 m the shoulders are at 0.82 m: the hands reach a 0.75 m table and 0.6 m ahead, and the stowed arms stay
    under the lidar's cone (§7.2). Slide it up for higher shelves and accept the arms in the scan.
  - The floor is out of reach at any height: kosha/ik.py (position only) gets the grasp point at most 0.40 m below
    the arm base, 0.16–0.40 m ahead of it. Just ahead of the base that is 0.30 m above the floor at 0.70 m, and
    0.20 m at 0.60 m. Floor picks would need a lower mount or a different arm; nav data does not need them.
- Arm bases at **x = 0, y = ±0.20**: directly above the drive axle, so an arm's load goes to the drive wheels and
  the casters equally, and 0.40 m apart, so both hands meet in front of the robot.
- Each arm bolts through an adapter plate (70 × 70 mm, 4× M5) to the shoulder plate. Power and CAN run down the
  mast's T-slot to the bay.
- Upright, not tilted 45° as YOR does: PiPER-X's own zero pose then folds the arm into the footprint (§8.2), and
  the wrist's forward reach is symmetric.

### §8.2 Poses

| pose | joint1…6 [°] | where the grasp point is |
|---|---|---|
| stow | 0, 0, 0, 0, 0, 0 (AgileX's zero) | folded back over itself; gripper ahead of the plate at 0.93 m; inside the footprint and under the lidar's cone |
| ready | 0, 68.4, −16.5, −2.0, 0, 0 | 0.30 m ahead and 0.05 m above the arm base, approach 45° down |

Drive with the arms stowed.

## §9 Mass and centre of mass

| part | kg | where (x, z) |
|---|---|---|
| frame, decks, posts, mounts, wiring | 13.0 | across the bay |
| battery | 11.0 | −0.21, 0.25 |
| Thor | 1.6 | +0.20, 0.17 |
| power electronics | 4.0 | +0.03, 0.20 |
| casters (4) | 2.8 | corners |
| mast, braces, post | 2.65 | −0.10 |
| head (plate, lidar, 4 cameras) | 1.05 | 1.41 |
| shoulder plate and clamps | 1.8 | 0.70 |
| hub motors (2) and trailing arms (2) | 10.2 | 0, 0.10 |
| PiPER-X with gripper (2) | 9.7 | |
| **total** | **58.4** | CoM at rest, stowed: **MEASURED** x −0.048, y 0.000, z 0.359 m |

Masses are estimates from datasheets where they exist (battery, Thor, arms, motors) and from the material otherwise.
The CoM sits 48 mm behind the axle with the arms stowed (the battery's counterweight), and moves to −0.032 at ready,
−0.019 with 1.5 kg in each hand and +0.019 with both arms reaching 0.60 m forward (§5.4).

## §10 Bill of materials

| item | qty | unit | total | source |
|---|---|---|---|---|
| ZLTECH ZLLG80-ASM250-4096 8" hub motor | 2 | $115 | $230 | [aifitlab](https://aifitlab.com/products/zhongling-zllg80-asm250-4096-v2-02-motor) |
| ZLTECH ZLAC8015D dual driver | 1 | $158 | $158 | [made-in-china](https://zltech-hubmotor.en.made-in-china.com/product/GFTAuCzSbKVf/China-Zltech-Zlac8015D-24V-36V-48V-15A-30A-500W-3-Phase-Canopen-RS485-AC-DC-Hub-Servo-Motor-Driver-for-Automatic-Delivery-Robot.html) |
| Service Caster 4×2" polyurethane, ball bearing | 4 | $40 | $161 | [Zoro](https://www.zoro.com/service-caster-4-inch-polyurethane-wheel-swivel-caster-with-ball-bearing-scc-30cs420-ppub/i/G305436228/) |
| 80/20 40-4040 extrusion | 5 m | $36/m | $180 | [Steiner](https://steinerelectric.com/Catalog/80-20-T-Slotted-Framing-And-Components/T-Slotted-Profiles/Metric-T-Slotted-Profiles/40mm-X-40mm-T-SLOTTED-EXTRUSION-4M-BAR-517422) |
| brackets, T-nuts, gussets, fasteners | | | $150 | estimate |
| aluminium decks (5 mm, 3 mm), shoulder and head plates, cut | | | $150 | estimate |
| trailing arms, bearings, 2 coil-overs | | | $150 | estimate |
| USB-CAN adapter for the base | 1 | $40 | $40 | estimate |
| **drive and frame** | | | **$1,219** | |
| 24 V 50 Ah LiFePO4 (check BMS ≥ 60 A) | 1 | $315 | $315 | [LiTime](https://www.litime.com/products/litime-24v-50ah-tm-bluetooth-lifepo4-battery) |
| 29.2 V 10 A LiFePO4 charger | 1 | $80 | $80 | estimate |
| Victron SmartShunt 500 A | 1 | $100 | $100 | [store](https://www.solar-electric.com/victron-energy-smartshunt-500a-50mv-battery-shunt.html) |
| Mean Well DDR-240B-24 | 3 | $101 | $303 | [Bravo](https://bravoelectro.com/ddr-240b-24.html) |
| Albright SW80 24 V contactor | 1 | $55 | $55 | [Liftsplus](https://liftsplus.com/products/contactor-24v-al-sw80-24) |
| Schneider XB5AS8442 e-stop | 2 | $30 | $60 | [Bürklin](https://www.buerklin.com/en/p/schneider-electric/emergency-stop/xb5as8442/05P3304) |
| time-delay relay, precharge resistor | | | $30 | estimate |
| ANL and branch fuses, key switch, Anderson SB50, wire, lugs | | | $150 | estimate |
| **power and safety** | | | **$1,093** | |
| Livox Mid-360 | 1 | $979 | $979 | [DroneXL](https://dronexl.co/2026/09/21/livox-mid-360l-lidar-half-point-rate-robots/) |
| Orbbec Gemini 335L | 1 | $359 | $359 | [Orbbec](https://store.orbbec.com/products/gemini-335l) |
| Arducam OV9782 global-shutter USB | 3 | $95 | $285 | [Newegg](https://www.newegg.com/p/3C6-005Y-00866) |
| Xsens MTi-3 dev kit | 1 | $417 | $417 | [Arrow](https://www.arrow.com/en/products/mti-3-5a-dk/xsens-technologies-bv) |
| powered USB 3 hub, cables, printed mounts | | | $80 | estimate |
| **sensors** | | | **$2,120** | |
| Jetson AGX Thor developer kit | 1 | $5,499 | $5,499 | [NVIDIA](https://developer.nvidia.com/embedded/faq) |
| 2 TB NVMe | 1 | $150 | $150 | estimate |
| travel router for the teleop link | 1 | $60 | $60 | estimate |
| **compute** | | | **$5,709** | |
| AgileX PiPER-X with gripper | 2 | $1,999 list / $4,250 | $3,998 / $8,500 | [AgileX](https://global.agilex.ai/collections/all), [distributor](https://www.roboticscenter.ai/store/product/agilex-piper-x) |
| **total** | | | **$14,139 at list / $18,641 from a distributor** | |

| tier | what | cost |
|---|---|---|
| nav-data rig, Orin | base, sensors, AGX Orin 64GB dev kit, no arms | **$7,641** |
| nav-data rig, Thor | base, sensors, Thor, no arms | $10,141 |
| Kosha | + 2× PiPER-X at list (or PiPER) | **$14,139** |
| Kosha, arms from a distributor | | $18,641 |

For comparison: YOR $9,207 (with a Raspberry Pi as compute), Pixel < $15k, I2RT FLOW base alone $4,999 (no battery)
and LinearBot from $18,999, Mobile ALOHA $31.8k. Thor is 40% of Kosha's cost; the base itself is $2.3k.

## §11 Data format

### §11.1 Episodes

One episode is one rosbag2 **MCAP** with ROS 2 Jazzy types. The sim writes the same topics, frames and types the
real drivers will, so one converter serves both.

| topic | type | rate | source on the robot |
|---|---|---|---|
| `/livox/lidar` | `sensor_msgs/PointCloud2` (x, y, z, intensity, t offset) | 10 Hz | livox_ros_driver2 |
| `/livox/imu` | `sensor_msgs/Imu` | 200 Hz | Mid-360 |
| `/imu/base` | `sensor_msgs/Imu` | 200 Hz | MTi-3 |
| `/cam/{front,left,right,rear}/image/compressed` | `sensor_msgs/CompressedImage` (JPEG) | 30 Hz | Orbbec, UVC |
| `/cam/front/depth` | `sensor_msgs/Image` (16UC1, mm) | 30 Hz | Orbbec |
| `/cam/*/camera_info` | `sensor_msgs/CameraInfo` | with each image | calibration |
| `/joint_states` | `sensor_msgs/JointState` | 50 Hz | arms, wheels |
| `/wheel_ticks` | `std_msgs/Int64MultiArray` (left, right) | 50 Hz | ZLAC8015D |
| `/odom` | `nav_msgs/Odometry` (wheel odometry) | 50 Hz | from the ticks |
| `/cmd_vel` | `geometry_msgs/Twist` | 50 Hz | the operator |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | | robot_state_publisher |
| `/gt/odom` | `nav_msgs/Odometry` | 50 Hz | sim only; LIO on the robot |

### §11.2 Rates

Lidar ~5 MB/s, front RGB-D ~14 MB/s with PNG depth, three JPEG cameras ~12 MB/s: ~30–45 MB/s, 110–160 GB/h.

### §11.3 Stamps and odometry

- `header.stamp` is the sensor's time (PTP or driver); the bag's log time is the arrival time on Thor. Both are kept.
- `/odom` integrates the logged ticks with the calibrated radius and track. The episode's `calibration.yaml` keeps
  the radius, track, counts per rev and the ticks at the start, so `/odom` can be recomputed offline, or with a
  better track later. `scripts/bag_check.py` reruns it and requires an exact match (**MEASURED**: 4e-16 m worst over
  2,400 samples).
- The track is an *effective* track, calibrated by spinning in place. In the sim the rigid tyres scrub, and the
  scrub depends on the turn rate (**MEASURED**, spun in place): the robot turns as if its track were 0.544 m at
  0.3 rad/s, 0.539 m at 0.5, 0.534 m at 0.77 and 0.530 m at 1.0, stowed or ready alike. One track is therefore good
  to about 3% of the turning. Real tyres scrub too; the real robot's EKF takes its yaw rate from the MTi-3 (§7.5).
- Odometry from ticks round a 4 m square at 0.8 m/s, track calibrated at 1 rad/s: **MEASURED** in §5.4.
- A 40 s teleop episode in the sim (`--feasibility`: hands circling, 5 s straight and 5 s turning in turn, 0.77
  rad/s): /odom ends **9.6 cm (1.37%/m) and 6.6°** off ground truth over 6.97 m and 654° of turning (1.0% of it).

### §11.4 The sim's recorder

`scripts/kosha_xr_teleop.py --record` (or `--feasibility`) writes the same episode as §11.1, in sim time:
- IMUs at the 240 Hz physics rate; joints, ticks, odometry, ground truth and `/tf` at the 60 Hz control tick;
  cameras and depth at 30 Hz; the lidar at 10 Hz.
- The lidar sweeps as the Mid-360 does: each of a frame's 20,000 rays has a fixed time in the 0.1 s frame, and each
  physics step casts only the rays due in it (~830). Each point keeps its time offset, so a moving robot smears the
  cloud as the real one does, and LIO has to deskew it.
- Cameras render at 640 × 400 (the real ones 1280 × 800) to leave room for CloudXR on an 8 GB GPU. On a bigger GPU,
  `--camera-res 1280x800` renders the real size and `--xr-resolution 1.0` streams the full stereo render (default
  ×0.5). Neither is measured yet.

**MEASURED** on an RTX 5050 Laptop GPU (8 GB): with all four cameras and the lidar, the grid world holds **36.6 Hz** of
control (target ≥ 30) at **2.3 GB** peak VRAM (target ≤ 7 GB). The 40 s episode was 0.95 GB (25 MB/s), with
nothing dropped. The CloudXR stream to the Quest comes on top of that and has not been measured yet. The VRAM
target is the GPU's total less 1.15 GB for that stream (an estimate: 7.0 GB on this card).

## §12 Risks and open items

| item | risk | plan |
|---|---|---|
| PiPER-X availability | sold out at list | PiPER fits the same mount, supply, bus and driver |
| arm brakes | unpowered arms fall | stow before an e-stop drill; ask AgileX; consider keeping the arm rails off the e-stop (as now) |
| battery BMS | 30–50 A BMS trips on drive peaks | choose ≥ 60 A, or limit the ZLAC current |
| Thor PTP | MGBE timestamping issues reported | `ethtool -T`; fall back to the 335Le's PTP or to arrival stamps |
| side camera lens | stock 70° leaves gaps | wide M12 lens; or a fourth side camera |
| near-field blind zone | nothing sees the floor within 1.03 m of the axle (1.10 m within ±30°, §7.10) | stowed arms keep the front clear; phase-2 bumper lidar |
| front camera and the hands | the head camera does not see the hands at ready (§7.10) | phase-2 wrist cameras before recording manipulation |
| 10° ramps | the front casters lift under drive torque (§5.4) | drive ramps slowly; check the trailing arm's anti-squat on the real one |
| wheel odometry heading | tyres scrub by an amount that depends on the turn rate (§11.3) | fuse the MTi-3's yaw rate; calibrate the track at the usual turn rate |
| caster shimmy | 4" casters flutter at speed | ball-bearing swivels, 1.2 m/s cap, a damped swivel if needed |
| suspension tuning | the 5 kN/m rate and 150 N preload are calculated, not tested | adjustable preload collars on the coil-overs |
| Isaac sim fidelity | PhysX has no rolling resistance; cylinder contacts; ideal sensors; casters are frictionless balls | treat sim numbers as design checks, not predictions |
| CloudXR on 8 GB | the sensors leave 5 GB, but the stereo stream is not measured yet (§11.4) | drop camera resolution or the side cameras in the sim if it stutters; or a GPU over 8 GB |
| cameras at the real size | at 1280 × 800 the recorder's one writer thread JPEG-encodes 4× the pixels (§11.4) | run `--feasibility --camera-res 1280x800` and `bag_check.py`; if it drops, encode on more threads |
| encoder resolution | "4096 lines" may be 4096 or 16384 counts/rev | read it off the driver |
