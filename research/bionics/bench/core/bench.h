// 單關節台架的控制核心。控制板與虛擬台架編譯同一份檔案；這裡不碰任何硬體。
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace bench {

// ---------- 固定參數 ----------
constexpr int K = 12;                    // 每條曲線的餘弦係數個數
constexpr int NS = 40;                   // 0.4 s，每秒 100 點
constexpr float H = 0.4f;                // 曲線長度 (s)
constexpr uint32_t TICK_US = 2000;       // 500 Hz
constexpr float PI_F = 3.14159265358979f;

struct Limits {                          // 遠低於電機極限（17 N·m、44 rad/s）
  float tau = 6.0f, tauLoad = 4.0f;      // N·m
  float q = 1.2f, w = 12.0f;             // rad, rad/s
  float temp = 70.0f, shell = 65.0f;     // °C：電機自報、外殼
  float vmin = 24.5f, vmax = 34.0f;      // V；電源調到 28 V，洩放板 33 V
  uint32_t feedbackUs = 10000;           // 電機超過這段時間沒回覆就停
  uint32_t coastUs = 1000000;            // 沒有新曲線、滑行超過這段時間就停
};

// ---------- RobStride 02 私有協議（29 位 ID，CAN 2.0，1 Mbps）----------
struct Frame { uint32_t id; uint8_t d[8]; };
constexpr float P_MAX = 12.57f, V_MAX = 44.0f, T_MAX = 17.0f;
constexpr uint8_t HOST = 0xFD;

inline float clampf(float x, float a) { return x > a ? a : (x < -a ? -a : x); }
inline uint16_t enc(float x, float a) { return (uint16_t)lroundf((clampf(x, a) + a) * 65535.0f / (2 * a)); }
inline float dec(uint16_t u, float a) { return u * (2 * a) / 65535.0f - a; }
inline uint32_t canId(uint8_t type, uint16_t data, uint8_t motor) { return ((uint32_t)type << 24) | ((uint32_t)data << 8) | motor; }

// 只送力矩：電機內部的 kp、kd 為 0，反射由控制板計算
inline Frame torqueFrame(uint8_t motor, float tau) {
  Frame f{canId(1, enc(tau, T_MAX), motor), {0}};
  uint16_t z = enc(0, P_MAX);
  f.d[0] = z >> 8; f.d[1] = z & 255; f.d[2] = z >> 8; f.d[3] = z & 255;
  return f;
}
inline Frame simpleFrame(uint8_t type, uint8_t motor, uint8_t b0 = 0) { Frame f{canId(type, HOST, motor), {0}}; f.d[0] = b0; return f; }
inline Frame enableFrame(uint8_t m) { return simpleFrame(3, m); }
inline Frame stopFrame(uint8_t m, bool clear = false) { return simpleFrame(4, m, clear); }
// 寫入 canTimeout (0x7028)，每 1 = 50 µs：電機自己在收不到命令時停下
inline Frame timeoutFrame(uint8_t m, uint32_t us) {
  Frame f = simpleFrame(18, m); uint32_t n = us / 50;
  f.d[0] = 0x28; f.d[1] = 0x70; memcpy(f.d + 4, &n, 4); return f;
}
// 寫入 run_mode (0x7005) = 0：運控模式
inline Frame modeFrame(uint8_t m) { Frame f = simpleFrame(18, m); f.d[0] = 0x05; f.d[1] = 0x70; return f; }

struct Motor { float q = 0, w = 0, tau = 0, temp = 0; uint8_t fault = 0, mode = 0, id = 0; uint32_t seen = 0; bool ok = false; };

inline bool readFeedback(const Frame& f, Motor& m, uint32_t now) {
  if (((f.id >> 24) & 0x1F) != 2 || (f.id & 0xFF) != HOST) return false;
  uint8_t id = (f.id >> 8) & 0xFF;
  if (m.id && id != m.id) return false;
  auto u = [&](int i) { return (uint16_t)((f.d[i] << 8) | f.d[i + 1]); };
  m.q = dec(u(0), P_MAX); m.w = dec(u(2), V_MAX); m.tau = dec(u(4), T_MAX); m.temp = u(6) / 10.0f;
  m.fault = (f.id >> 16) & 0x3F; m.mode = (f.id >> 22) & 3; m.seen = now; m.ok = true;
  return true;
}

// ---------- 電腦與控制板之間的封包：A5 5A 類型 長度 內容 CRC16 ----------
enum : uint8_t { P_CURVE = 1, P_LOAD = 2, P_MODE = 3, P_GAINS = 4, P_TELE = 10 };
#pragma pack(push, 1)
struct Curve { uint32_t seq, t0; float q[K], tau[K]; };          // t0：上層讀狀態的時間（控制板時鐘）
struct Pulse { uint32_t at, dur; float tau; };                   // ms, ms, N·m
struct Load { float bias, amp, freq, phase; Pulse p[8]; };
struct Mode { uint8_t cmd; };                                     // 0 停、1 啟動、2 清除故障
struct Gains { float kp, kd; };
struct Tele { uint32_t t; float q, w, tau, cmd, loadCmd, loadTau, vbus, temp, loadTemp, shell, ambient; int32_t force; uint32_t seq, maxGap; uint8_t state, fault; };
#pragma pack(pop)

inline uint16_t crc16(const uint8_t* p, int n, uint16_t c = 0xFFFF) {
  while (n--) { c ^= (uint16_t)*p++ << 8; for (int i = 0; i < 8; i++) c = c & 0x8000 ? (c << 1) ^ 0x1021 : c << 1; }
  return c;
}
inline int pack(uint8_t type, const void* body, uint8_t n, uint8_t* out) {
  out[0] = 0xA5; out[1] = 0x5A; out[2] = type; out[3] = n; memcpy(out + 4, body, n);
  uint16_t c = crc16(out + 2, n + 2); out[4 + n] = c & 255; out[5 + n] = c >> 8; return n + 6;
}
struct Parser {
  uint8_t b[262]; int n = 0; uint32_t bad = 0;
  // 收到完整封包時回傳類型，否則 0；內容在 b+4，長度在 b[3]
  uint8_t feed(uint8_t x) {
    b[n++] = x;
    if (n == 1 && b[0] != 0xA5) n = 0;
    if (n == 2 && b[1] != 0x5A) { n = x == 0xA5; b[0] = x; }
    if (n < 4 || n < b[3] + 6) return 0;
    int len = b[3]; n = 0;
    uint16_t c = b[4 + len] | (b[5 + len] << 8);
    if (c != crc16(b + 2, len + 2)) { bad++; return 0; }
    return b[2];
  }
};

// ---------- 控制核心 ----------
enum State : uint8_t { IDLE = 0, RUN = 1, COAST = 2, FAULT = 3 };
enum Fault : uint8_t { F_NONE = 0, F_ESTOP, F_FEEDBACK, F_HOST, F_ANGLE, F_SPEED, F_TEMP, F_VOLT, F_MOTOR, F_LOOP };

struct Core {
  Limits lim;
  Motor joint, load;
  float shell = NAN, ambient = NAN;        // 熱敏電阻；沒接時是 NaN
  float vbus = 0, kp = 20, kd = 0.5f;
  State state = IDLE; Fault fault = F_NONE;
  bool have = false, haveLoad = false;
  Curve c{}; Load l{};
  uint32_t lastGood = 0, started = 0, lastTick = 0, maxGap = 0, slow = 0, rejected = 0;
  float cmd = 0, loadCmd = 0;

  static bool finite(const float* p, int n) { for (int i = 0; i < n; i++) if (!isfinite(p[i])) return false; return true; }

  void eval(float t, float& q, float& w, float& tau) const {
    q = w = tau = 0;
    for (int k = 0; k < K; k++) {
      float a = PI_F * k / H, s = sqrtf((k ? 2.0f : 1.0f) / NS), co = cosf(a * t) * s;
      q += c.q[k] * co; tau += c.tau[k] * co; w -= c.q[k] * a * sinf(a * t) * s;
    }
  }

  void onPacket(uint8_t type, const uint8_t* b, uint8_t n, uint32_t now) {
    if (type == P_CURVE && n == sizeof(Curve)) {
      Curve x; memcpy(&x, b, n);
      int32_t age = (int32_t)(now - x.t0);
      bool ok = finite(x.q, 2 * K) && age >= 0 && age < (int32_t)(H * 1e6f) && (!have || (int32_t)(x.seq - c.seq) > 0);
      if (!ok) { rejected++; return; }
      c = x; have = true;
    } else if (type == P_LOAD && n == sizeof(Load) && state != RUN && state != COAST) {
      Load x; memcpy(&x, b, n);
      bool ok = finite(&x.bias, 4); for (auto& p : x.p) ok = ok && isfinite(p.tau);
      if (ok) { l = x; haveLoad = true; } else rejected++;
    } else if (type == P_GAINS && n == sizeof(Gains) && state != RUN && state != COAST) {
      Gains g; memcpy(&g, b, n);
      if (g.kp >= 0 && g.kp <= 60 && g.kd >= 0 && g.kd <= 2) { kp = g.kp; kd = g.kd; } else rejected++;
    } else if (type == P_MODE && n == 1) {
      if (b[0] == 0) { state = state == FAULT ? FAULT : IDLE; have = false; }
      else if (b[0] == 1) arm(now);
      else if (b[0] == 2 && state == FAULT) { state = IDLE; fault = F_NONE; have = false; maxGap = 0; slow = 0; }
    } else rejected++;
  }

  bool healthy(uint32_t now) const {
    return joint.ok && load.ok && now - joint.seen < lim.feedbackUs && now - load.seen < lim.feedbackUs && vbus > lim.vmin && vbus < lim.vmax;
  }
  // 啟動條件：兩個電機都在線、電壓正常、幾乎靜止，而且曲線起點就在目前角度附近
  void arm(uint32_t now) {
    if (state != IDLE || !have || !healthy(now) || fabsf(joint.w) > 0.3f || fabsf(joint.q) > lim.q) return;
    float q, w, tau; eval((now - c.t0) * 1e-6f, q, w, tau);
    if (fabsf(q - joint.q) > 0.2f) return;
    state = RUN; started = lastGood = now; maxGap = slow = 0;
  }
  void trip(Fault f) { if (state != FAULT) { fault = f; state = FAULT; } }

  // 每 2 ms 呼叫一次；回傳 true 才送力矩，否則送停止命令
  bool tick(uint32_t now, bool estop) {
    uint32_t gap = lastTick ? now - lastTick : TICK_US; lastTick = now;
    cmd = loadCmd = 0;
    if (state == RUN || state == COAST) {
      if (gap > maxGap) maxGap = gap;
      slow = gap > 2 * TICK_US ? slow + 1 : 0;
      if (estop) trip(F_ESTOP);
      else if (now - joint.seen > lim.feedbackUs || now - load.seen > lim.feedbackUs) trip(F_FEEDBACK);
      else if (joint.fault || load.fault) trip(F_MOTOR);
      else if (!(vbus > lim.vmin && vbus < lim.vmax)) trip(F_VOLT);
      else if (fabsf(joint.q) > lim.q) trip(F_ANGLE);
      else if (fabsf(joint.w) > lim.w) trip(F_SPEED);
      else if (joint.temp > lim.temp || load.temp > lim.temp || shell > lim.shell) trip(F_TEMP);
      else if (slow >= 5) trip(F_LOOP);
    }
    if (state != RUN && state != COAST) return false;
    float t = (int32_t)(now - c.t0) * 1e-6f;
    if (have && t >= 0 && t < H) {
      float q, w, tau; eval(t, q, w, tau);
      cmd = clampf(tau + kp * (q - joint.q) + kd * (w - joint.w), lim.tau);
      state = RUN; lastGood = now;
    } else {                                   // 曲線播完還沒有新的：只留阻尼，慢下來
      state = COAST; cmd = clampf(-1.0f * joint.w, lim.tau);
      if (now - lastGood > lim.coastUs) { trip(F_HOST); cmd = 0; return false; }
    }
    if (state == RUN && haveLoad) {
      float s = (now - started) * 1e-6f, x = l.bias + l.amp * sinf(2 * PI_F * l.freq * s + l.phase);
      uint32_t ms = (now - started) / 1000;
      for (auto& p : l.p) if (ms >= p.at && ms - p.at < p.dur) x += p.tau;
      loadCmd = clampf(x * (s < 1 ? s : 1), lim.tauLoad);
    }
    return true;
  }
  Tele tele(uint32_t now, int32_t force) const {
    return {now, joint.q, joint.w, joint.tau, cmd, loadCmd, load.tau, vbus, joint.temp, load.temp, shell, ambient, force, c.seq, maxGap, (uint8_t)state, (uint8_t)fault};
  }
};
// 10 kΩ NTC（B=3950）接地，10 kΩ 上拉到 3.3 V。斷線或短路回傳 NaN
inline float ntc(float ratio) {
  if (!(ratio > 0.02f && ratio < 0.98f)) return NAN;
  return 1.0f / (1.0f / 298.15f + logf(ratio / (1 - ratio)) / 3950.0f) - 273.15f;
}
}  // namespace bench
