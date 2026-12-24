// Teensy 4.1 韌體：500 Hz 本地控制。控制邏輯都在 bench.h，這裡只接硬體。
// 接線見 ../README.md。兩個電機各用一條 CAN，所以都可以保留出廠 ID。
#include <FlexCAN_T4.h>
#include "bench.h"
using namespace bench;

constexpr int PIN_VBUS = A0, PIN_ESTOP = A1, PIN_SHELL = A2, PIN_AMBIENT = A3, PIN_HX_DT = 4, PIN_HX_SCK = 5;
constexpr float VBUS_SCALE = 3.3f / 4095 * 11.0f;   // 100 kΩ : 10 kΩ 分壓；33 V 對應 3.0 V
constexpr float ESTOP_CUT = 15.0f;                  // A1 量繼電器線圈端；按下急停就立刻變 0，不必等母線放電

FlexCAN_T4<CAN1, RX_SIZE_256, TX_SIZE_16> can1;     // 關節電機：22 TX、23 RX
FlexCAN_T4<CAN2, RX_SIZE_256, TX_SIZE_16> can2;     // 負載電機：1 TX、0 RX
Core core;
Parser parser;
uint32_t nextTick, n = 0;
int32_t force = 0;
bool enabled = false;


template <class C> void send(C& can, const Frame& f) {
  CAN_message_t m; m.id = f.id; m.flags.extended = 1; m.len = 8; memcpy(m.buf, f.d, 8); can.write(m);
}
template <class C> void receive(C& can, Motor& motor) {
  CAN_message_t m;
  while (can.read(m)) {
    if (!m.flags.extended) continue;
    Frame f; f.id = m.id; memcpy(f.d, m.buf, 8);
    if (!motor.id && ((f.id >> 24) & 0x1F) == 0) motor.id = (f.id >> 8) & 0xFF;   // 掃描 ID 的回覆
    else if (motor.id) readFeedback(f, motor, micros());
  }
}
template <class C> void discover(C& can, Motor& motor) {
  for (int id = 1; id < 128 && !motor.id; id++) { send(can, simpleFrame(0, id)); delay(2); receive(can, motor); }
  if (!motor.id) return;
  send(can, stopFrame(motor.id, true)); delay(5);
  send(can, modeFrame(motor.id)); delay(5);
  send(can, timeoutFrame(motor.id, 20000)); delay(5);
}
template <class C> void lookFor(C& can, Motor& motor) {
  if (motor.id && micros() - motor.seen < 200000) return;
  motor = Motor(); discover(can, motor); motor.seen = micros();
}
// HX711 只用於靜態校正，每秒 80 次；沒有新數據就立刻返回
void readForce() {
  if (digitalReadFast(PIN_HX_DT)) return;
  uint32_t v = 0;
  for (int i = 0; i < 25; i++) {
    digitalWriteFast(PIN_HX_SCK, HIGH); delayMicroseconds(1);
    if (i < 24) v = (v << 1) | digitalReadFast(PIN_HX_DT);
    digitalWriteFast(PIN_HX_SCK, LOW); delayMicroseconds(1);
  }
  force = (int32_t)(v << 8) >> 8;
}

void setup() {
  Serial.begin(2000000);
  analogReadResolution(12); analogReadAveraging(4);
  pinMode(PIN_HX_DT, INPUT); pinMode(PIN_HX_SCK, OUTPUT); digitalWriteFast(PIN_HX_SCK, LOW);
  can1.begin(); can1.setBaudRate(1000000);
  can2.begin(); can2.setBaudRate(1000000);
  nextTick = micros() + TICK_US;
}

void loop() {
  while (Serial.available()) {
    uint8_t type = parser.feed(Serial.read());
    if (type) core.onPacket(type, parser.b + 4, parser.b[3], micros());
  }
  receive(can1, core.joint); receive(can2, core.load);
  uint32_t now = micros();
  if ((int32_t)(now - nextTick) < 0) return;
  nextTick += TICK_US;
  if ((int32_t)(now - nextTick) > (int32_t)TICK_US) nextTick = now + TICK_US;   // 落後太多就重新對齊

  core.vbus = analogRead(PIN_VBUS) * VBUS_SCALE;
  if (n % 50 == 0) { core.shell = ntc(analogRead(PIN_SHELL) / 4095.0f); core.ambient = ntc(analogRead(PIN_AMBIENT) / 4095.0f); }
  bool run = core.tick(now, analogRead(PIN_ESTOP) * VBUS_SCALE < ESTOP_CUT);
  // 不在運轉時才掃描，掃描會佔用迴圈。電機斷過電就要重新設定，所以失聯 0.2 秒後從頭找
  if (!run && core.vbus > core.lim.vmin && n % 500 == 0) {
    lookFor(can1, core.joint); lookFor(can2, core.load); core.lastTick = 0; nextTick = micros() + TICK_US;
  }
  if (run && !enabled) { send(can1, enableFrame(core.joint.id)); send(can2, enableFrame(core.load.id)); }
  else if (run) { send(can1, torqueFrame(core.joint.id, core.cmd)); send(can2, torqueFrame(core.load.id, core.loadCmd)); }
  else {                                              // 停止命令也會帶回狀態，所以只接一個電機也能讀數
    if (core.joint.id) send(can1, stopFrame(core.joint.id));
    if (core.load.id) send(can2, stopFrame(core.load.id));
  }
  enabled = run;
  readForce();
  if (Serial.availableForWrite() > 128) {
    Tele t = core.tele(now, force); uint8_t b[128];
    Serial.write(b, pack(P_TELE, &t, sizeof t, b));
  }
  n++;
}
