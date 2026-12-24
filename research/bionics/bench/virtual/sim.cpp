// 虛擬台架：兩個電機同軸、一根帶配重的擺臂、CAN 匯流排、電源與洩放板。執行的是真正的 firmware.ino。
// 電機端的協議解碼故意另寫一份，不共用 bench.h，這樣兩邊寫錯才會被發現。
#include <random>
#include "Arduino.h"
#include "FlexCAN_T4.h"
SerialStub Serial;
#include "../firmware/firmware.ino"

struct Params {                 // 由 Python 傳入，順序要一致
  double J, mgl, visc, coul, lag, gain, loss, canDelay, wNoise, qNoise, q0;
  double dropRate;              // CAN 丟包率
  double heatSpeed, ambient;    // 熱的時間加速倍數（只加速熱，不加速控制）、室溫 °C
  double t0;                    // 控制板時鐘的起點 (µs)，用來測 32 位溢位
};
struct Faults { int estop, jointDead, loadDead, jointHot, motorFault, shellOpen, loadHot; double vsupply; };

static Params P; static Faults X;
static std::mt19937 rng;
static double now_ = 0, q_, w_, vb_, coil_[2], shell_;
struct M { bool on; uint8_t id; double target, tau; uint32_t timeoutUs; double last; };
static M mot[2];
struct Pending { double at; CAN_message_t m; };
static std::deque<Pending> toMotor[2], toBoard[2];
static double uni() { return std::uniform_real_distribution<>(0, 1)(rng); }
static double gauss(double s) { return std::normal_distribution<>(0, 1)(rng) * s; }

uint32_t micros() { return (uint32_t)(uint64_t)now_; }
void busWrite(int b, const CAN_message_t& m) { if (uni() >= P.dropRate) toMotor[b].push_back({now_ + P.canDelay, m}); }
bool busRead(int b, CAN_message_t& m) {
  if (toBoard[b].empty() || toBoard[b].front().at > now_) return false;
  m = toBoard[b].front().m; toBoard[b].pop_front(); return true;
}
int analogRead(int pin) {
  if (pin == A2 || pin == A3) {
    if (pin == A2 && X.shellOpen) return 4095;
    double r = exp(3950 * (1 / ((pin == A2 ? shell_ : P.ambient) + 273.15) - 1 / 298.15));   // 以 10 kΩ 為單位
    return (int)lround(4095 * r / (1 + r) + gauss(1));
  }
  double v = pin == A0 ? vb_ : (X.estop ? 0 : X.vsupply);
  int r = (int)lround(v / 11.0 / 3.3 * 4095 + gauss(2)); return r < 0 ? 0 : r > 4095 ? 4095 : r;
}
// HX711：每 12.5 ms 有一筆新數據，用時脈逐位讀出。讀數 = 偏移 + 比例 × 擺臂真正頂出的力矩
static uint32_t hxWord = 0; static int hxBit = -1; static double hxNext = 0;
static double force_ = 0;
int digitalReadFast(int) {
  if (hxBit >= 0) return (hxWord >> (24 - hxBit)) & 1;
  return now_ < hxNext;
}
void digitalWriteFast(int, int v) {
  if (!v) { if (hxBit >= 25) { hxBit = -1; hxNext = now_ + 12500; } return; }
  if (hxBit < 0) { hxBit = 0; hxWord = (uint32_t)(int32_t)lround(-20000 + 50000 * force_ + gauss(100)) & 0xFFFFFF; }
  hxBit++;
}

static void motorHandle(int i, const CAN_message_t& m) {
  M& a = mot[i];
  if (vb_ < 12 || (i ? X.loadDead : X.jointDead) || (m.id & 0xFF) != a.id) return;
  int type = m.id >> 24, host = (m.id >> 8) & 0xFF; a.last = now_;
  double sign = i ? -1 : 1;                              // 兩個電機面對面，負載電機的正方向相反
  CAN_message_t r; r.flags.extended = true;
  if (type == 0) { r.id = ((uint32_t)a.id << 8) | 0xFE; r.id = (r.id & 0xFFFF00) | host; toBoard[i].push_back({now_ + P.canDelay, r}); return; }
  if (type == 1) { a.target = ((m.id >> 8) & 0xFFFF) / 65535.0 * 34.0 - 17.0; if (!a.on) a.target = 0; }
  else if (type == 3) { a.on = true; a.target = 0; }
  else if (type == 4) { a.on = false; a.target = 0; }
  else if (type == 18) { if (m.buf[0] == 0x28 && m.buf[1] == 0x70) a.timeoutUs = (m.buf[4] | m.buf[5] << 8 | m.buf[6] << 16) * 50u; }
  else return;
  auto put = [&](int k, double x, double lim) { int u = (int)lround((x + lim) / (2 * lim) * 65535); u = u < 0 ? 0 : u > 65535 ? 65535 : u; r.buf[k] = u >> 8; r.buf[k + 1] = u & 255; };
  put(0, sign * (q_ + gauss(P.qNoise)), 12.57); put(2, sign * (w_ + gauss(P.wNoise)), 44); put(4, a.tau, 17);
  int temp = (i ? X.loadHot : X.jointHot) ? 900 : (int)lround(coil_[i] * 10); r.buf[6] = temp >> 8; r.buf[7] = temp & 255;
  r.id = 2u << 24 | (uint32_t)(a.on ? 2 : 0) << 22 | (uint32_t)(!i && X.motorFault ? 1 : 0) << 16 | (uint32_t)a.id << 8 | 0xFD;
  if (uni() >= P.dropRate) toBoard[i].push_back({now_ + P.canDelay, r});
}

static double maxV = 0;
static void advance(double us) {
  while (us > 1e-9) {
    double h = us < 50 ? us : 50, dt = h * 1e-6; us -= h; now_ += h;
    for (int i = 0; i < 2; i++) while (!toMotor[i].empty() && toMotor[i].front().at <= now_) { auto m = toMotor[i].front().m; toMotor[i].pop_front(); motorHandle(i, m); }
    double pw = 0, tq = 0;
    for (int i = 0; i < 2; i++) {
      M& a = mot[i];
      if (a.timeoutUs && now_ - a.last > a.timeoutUs) { a.on = false; a.target = 0; }
      if (vb_ < 12) { a.on = false; a.timeoutUs = 0; a.target = 0; }
      a.tau += (a.target - a.tau) * (1 - exp(-dt / P.lag));
      double heat = P.loss * a.tau * a.tau, ht = dt * P.heatSpeed;      // 線圈 40 J/K，外殼 300 J/K：假設值
      double out = coil_[i] - (i ? P.ambient : shell_);
      coil_[i] += ht * (heat - out) / 40; if (!i) shell_ += ht * (out - (shell_ - P.ambient) / 1.5) / 300;
      double real = a.tau * P.gain * (1 - .001 * (coil_[i] - 25)), s = i ? -1 : 1; tq += s * real;
      pw += real * s * w_ + P.loss * a.tau * a.tau;
    }
    force_ = tq;
    w_ += dt * (tq - P.mgl * sin(q_) - P.visc * w_ - P.coul * tanh(w_ / .05)) / P.J; q_ += dt * w_;
    double vs = X.estop ? 0 : X.vsupply, i = vs > vb_ ? (vs - vb_) / .1 : 0;   // 電源不能吸收回灌
    if (vb_ > 33) i -= vb_ / 4.1;                                          // 洩放板
    vb_ += dt * (i - (pw + 2) / (vb_ > 5 ? vb_ : 5)) / 1e-3; if (vb_ < 0) vb_ = 0;
    if (vb_ > maxV) maxV = vb_;
  }
}
void delay(uint32_t ms) { advance(ms * 1000.0); }
void delayMicroseconds(uint32_t us) { advance(us); }

extern "C" {
void bench_reset(const Params* p, unsigned seed) {
  P = *p; X = {0, 0, 0, 0, 0, 0, 0, 28.0}; coil_[0] = coil_[1] = shell_ = P.ambient; hxBit = -1; hxNext = 0; force_ = 0; rng.seed(seed); now_ = P.t0; q_ = P.q0; w_ = 0; vb_ = 28; maxV = 0;
  mot[0] = {false, 1, 0, 0, 0, 0}; mot[1] = {false, 127, 0, 0, 0, 0};       // 故意用兩種不同的出廠 ID
  for (int i = 0; i < 2; i++) { toMotor[i].clear(); toBoard[i].clear(); }
  Serial.in.clear(); Serial.out.clear(); core = Core(); parser = Parser(); n = 0; force = 0; enabled = false;
  setup();
}
void bench_faults(const Faults* f) { X = *f; }
void bench_send(const uint8_t* b, int len) { Serial.in.insert(Serial.in.end(), b, b + len); }
int bench_recv(uint8_t* b, int cap) { int k = 0; while (k < cap && !Serial.out.empty()) { b[k++] = Serial.out.front(); Serial.out.pop_front(); } return k; }
void bench_run(double us) { double end = now_ + us; while (now_ < end) { loop(); advance(100); } }
void bench_freeze(double us) { advance(us); }                             // 控制板停住，物理繼續
void bench_kick(double dw) { w_ += dw; }
void bench_state(double* o) { o[0] = now_; o[1] = q_; o[2] = w_; o[3] = mot[0].tau; o[4] = mot[1].tau; o[5] = vb_; o[6] = maxV; o[7] = mot[0].on; o[8] = mot[1].on; o[9] = core.rejected + parser.bad; o[10] = coil_[0]; o[11] = coil_[1]; o[12] = shell_; }
}
