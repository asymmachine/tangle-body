// 假的 Arduino 介面：讓真正的 firmware.ino 在電腦上編譯並執行。時間由虛擬台架推進。
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <deque>
uint32_t micros();
void delay(uint32_t ms);
void delayMicroseconds(uint32_t us);
int analogRead(int pin);
int digitalReadFast(int pin);
void digitalWriteFast(int pin, int v);
inline void pinMode(int, int) {}
inline void analogReadResolution(int) {}
inline void analogReadAveraging(int) {}
constexpr int A0 = 14, A1 = 15, A2 = 16, A3 = 17, INPUT = 0, OUTPUT = 1, HIGH = 1, LOW = 0;
struct SerialStub {
  std::deque<uint8_t> in, out;
  void begin(int) {}
  int available() { return in.size(); }
  int read() { uint8_t b = in.front(); in.pop_front(); return b; }
  int availableForWrite() { return 4096; }
  void write(const uint8_t* b, int n) { out.insert(out.end(), b, b + n); }
};
extern SerialStub Serial;
