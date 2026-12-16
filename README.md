# Kosha

A DIY two-arm mobile base for collecting real-world navigation and manipulation data under **teleop only**
(no autonomy, no lidar). The design, the reasoning behind every part, and the sim's measurements are in
[`SPEC.md`](SPEC.md); working notes for the sim and teleop are in [`CLAUDE.md`](CLAUDE.md).

## Bill of materials (India sourcing)

Priced on 16 Dec 2026 for a build in India, with parts from **Robokits** and **Robu** where they stock them.
All prices in ₹ **including 18% GST** (Robokits lists ex-GST; 18% added). Rows marked *Estimate* are not
stocked by either store and are priced from other listings or SPEC §10's USD figures at ~₹90/$.

| | ₹ |
|---|---|
| Robot without arms | **₹2,64,504** |
| 2× AgileX PiPER-X (excl. import duty, freight) | **₹3,60,000** |
| **Total** | **₹6,24,504** |

By section: Drive ₹11,153, Frame ₹38,391, Power ₹53,517, Sensors ₹85,018, Compute ₹76,425, Arms ₹3,60,000.

| section | item | qty | unit | total | source | stock | notes |
|---|---|---|---|---|---|---|---|
| Drive | 8" 36V 350W BLDC hub motor with tyre (Hall), RKI-9012 | 2 | ₹2,603 | ₹5,206 | [Robokits](https://robokits.co.in/e-bike/hub-motor/8inch-36v-350w-bldc-hub-motor-with-tyre-for-e-bike-and-hoverboard) | In stock | Hall only (~90 counts/rev); fine for teleop, weak for odometry |
| Drive | Rhino RMCS-3001 BLDC driver 250W, RS485 Modbus, 15-48V 20A | 2 | ₹2,124 | ₹4,248 | [Robokits](https://robokits.co.in/motor-drives-drivers/dc-motor-driver/rhino-industrial-brushless-dc-motor-driver-bldc-250w-with-rs485-modbus-compatible-15-to-48v-20a) | In stock |  |
| Drive | Waveshare USB to RS485 (E), isolated | 1 | ₹1,699 | ₹1,699 | [Robu](https://robu.in/product/waveshare-usb-to-rs485-e-industrial-grade-isolated-bidirectional-converter-ft232rnl-chip-isolated-rs485-transceiver-circuit-and-rj45-port-with-t568b-pinout/) | Listed |  |
| Frame | Astro 4040 T-slot profile, 1 m | 6 | ₹1,389 | ₹8,333 | [Robokits](https://robokits.co.in/mechanical-parts/aluminium-profile-accessories/astro-anodized-heavy-duty-industrial-grade-aluminium-4040-t-slot-profile) | Pre-order |  |
| Frame | Built-in corner slot connector, 40 series | 24 | ₹61 | ₹1,473 | [Robokits](https://robokits.co.in/mechanical-parts/aluminium-profile-accessories) | Listed |  |
| Frame | T-nut M8 for 4040 (MOQ 10) | 100 | ₹6 | ₹649 | [Robokits](https://robokits.co.in/mechanical-parts/aluminium-profile-accessories) | Listed |  |
| Frame | T hammer screw M8x16 for 4040 (MOQ 10) | 50 | ₹5 | ₹236 | [Robokits](https://robokits.co.in/mechanical-parts/aluminium-profile-accessories) | Listed |  |
| Frame | 4" x 2" PU swivel caster, ball bearing | 4 | ₹800 | ₹3,200 | Local | Estimate |  |
| Frame | Coil-over shock, ~20 N/mm spring | 2 | ₹2,500 | ₹5,000 | Local | Estimate | Could drop: spring-loaded hinge instead (~₹1k) |
| Frame | Al decks + shoulder and head plates, laser cut | 1 | ₹13,500 | ₹13,500 | Local fabricator | Estimate | Could be 12 mm plywood for v1 (~₹3k) |
| Frame | Trailing arms and bearings | 1 | ₹6,000 | ₹6,000 | Local fabricator | Estimate |  |
| Power | Pro-Range 25.6V 30Ah 8S2P LiFePO4 pack | 1 | ₹12,699 | ₹12,699 | [Robu](https://robu.in/product/8s2p-lifepo4-battery-pack/) | Listed | Was 60Ah. ~190 W average without Thor/lidar: 768 Wh x 0.9 = ~3.6 h, still meets R7 (3 h) |
| Power | Pro-Range EV-300 charger 29.2V 10A, SB50 | 1 | ₹3,239 | ₹3,239 | [Robu](https://robu.in/product/pro-range-battery-charger-8s-lifepo4-29-2v-10a/) | Listed |  |
| Power | Mean Well DDR-240B-24 DC-DC, 24V 10A | 3 | ₹9,100 | ₹27,300 | Not on Robokits/Robu | Estimate | Compute rail + one per arm. Biggest cut left if the arms take 20-29 V directly |
| Power | 24V coil DC contactor, 80-100A | 1 | ₹3,000 | ₹3,000 | Local | Estimate |  |
| Power | LAY37 red mushroom e-stop, 1NO+1NC | 2 | ₹119 | ₹238 | [Robu](https://robu.in/product/ac-660v-10a-lay37-dpst-emergency-stop-push-button-switch/) | Listed |  |
| Power | T3230 DC24V time-delay relay | 1 | ₹649 | ₹649 | [Robu](https://robu.in/product/t3230-dc24v-digital-time-delay-relay-dual-led/) | Listed |  |
| Power | Anderson-type SB50 50A connector | 4 | ₹156 | ₹624 | [Robu](https://robu.in/product/600v-50a-anderson-power-connector-grey/) | Listed |  |
| Power | 22 mm key switch, 10A (contactor coil circuit) | 1 | ₹268 | ₹268 | [Robu](https://robu.in/product/cntd-cb2-bg21/) | Listed |  |
| Power | INA226 module + 75 mV shunt, read by the Pico | 1 | ₹1,500 | ₹1,500 | Local | Estimate | Replaces Victron SmartShunt (₹10k) |
| Power | Fuses + holders, precharge resistor, wire, lugs | 1 | ₹4,000 | ₹4,000 | Local | Estimate |  |
| Sensors | Orbbec Gemini 335L (front RGB-D) | 1 | ₹50,849 | ₹50,849 | [Robu](https://robu.in/product/orbbec-gemini335l-active-sereo-version-3d-camera/) | Listed | Only depth on the robot now |
| Sensors | Arducam OV9782 global-shutter UVC camera | 3 | ₹6,639 | ₹19,917 | [Robu](https://robu.in/product/arducam-120fps-global-shutter-color-usb-camera-board-1mp-ov9782-uvc-webcam-module-with-low-distortion-m12-lens-without-microphones/) | Listed |  |
| Sensors | WIT HWT901B 9-axis IMU, RS485 | 1 | ₹8,363 | ₹8,363 | [Robu](https://robu.in/product/wit-hwt901b-high-accuracy-485-9-axis-imu-sensor/) | Listed | Stands in for Xsens MTi-3 |
| Sensors | TP-Link UH700 powered USB 3.0 hub | 1 | ₹2,889 | ₹2,889 | [Robu](https://robu.in/product/tp-link-uh700-v4-powered-usb-hub-with-7-data-smart-charging-usb-3-0-ports/) | Listed |  |
| Sensors | Cables, printed mounts | 1 | ₹3,000 | ₹3,000 | Local | Estimate |  |
| Compute | ASUS NUC 14 Pro barebone, Core Ultra 5 125H | 1 | ₹45,000 | ₹45,000 | [nationalpc.in](https://nationalpc.in/barebone/asus-nuc-14-pro-kit-nuc14rvhu5-i5-125h-prosessor) | Estimate | Indian listings ₹40.9k-47k, mostly sold out |
| Compute | 32 GB DDR5-5600 SO-DIMM (2x16) | 1 | ₹12,000 | ₹12,000 | Local | Estimate |  |
| Compute | WD Black SN770 2TB NVMe | 1 | ₹12,709 | ₹12,709 | [Robu](https://robu.in/product/western-digital-black-sn770-2tb-m-2-2280-nvme-ssd/) | Listed |  |
| Compute | XL4016 step-down 12A, 24 to 19 V for the NUC | 1 | ₹316 | ₹316 | [Robokits](https://robokits.co.in/batteries-chargers/step-up-step-down-module/xl4016e1-dc-dc-12a-300w-step-down-5-40v-to-1.2-35v-adjustable-power-supply-module) | Listed | Hobby grade; NUC peaks ~6.3 A at 19 V |
| Compute | Raspberry Pi Pico (e-stop state + INA226 on USB) | 1 | ₹400 | ₹400 | Robu | Estimate |  |
| Compute | Travel router (GL.iNet class) | 1 | ₹6,000 | ₹6,000 | Local | Estimate |  |
| Arms | AgileX PiPER-X with gripper | 2 | ₹1,80,000 | ₹3,60,000 | [AgileX (import)](https://global.agilex.ai/collections/all) | Estimate | $1,999 list at ~₹90/$; excl. import duty and freight. Sold out at list; distributor $4,250 each |

### Where this BOM departs from SPEC §10

- **Drive:** neither store stocks ZLTECH servo hub motors or the ZLAC8015D. This BOM uses Robokits' 8" hoverboard hub
  motors (Hall sensors only, ~90 counts/rev against SPEC's 4096-line encoders) with one Rhino RMCS-3001 RS485 driver
  per wheel. Fine for driving under teleop; wheel odometry will be coarser than SPEC §5.2 assumes. Import the ZLTECH
  pair from aifitlab if the odometry matters.
- **Chassis IMU:** WIT HWT901B (Robu) in place of the Xsens MTi-3, with a weaker gyro bias.
- **Battery:** 25.6 V 30 Ah (768 Wh). Without the Thor and lidar the average draw is ~190 W (estimate), so
  768 Wh × 0.9 ≈ 3.6 h, which still meets R7 (≥ 3 h).
- **State of charge:** an INA226 and shunt read by the Pico, in place of the Victron SmartShunt.

### Cheaper still (not applied)

- Arms straight off the pack instead of through two DDR-240B-24s, if they accept 20–29.2 V: −₹18,200
- 12 mm plywood decks for v1 instead of laser-cut aluminium: −~₹10,500
- Two side cameras instead of three: −₹6,639
- Gemini 335 (₹37,459 on Robu) instead of the 335L, with shorter depth range: −₹13,390
- Re-check every price before ordering; the NUC 14 Pro in particular was out of stock at most Indian sellers.
