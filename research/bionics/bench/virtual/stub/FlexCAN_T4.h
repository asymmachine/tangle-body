#pragma once
#include "Arduino.h"
struct CAN_message_t { uint32_t id = 0; struct { bool extended = false; } flags; uint8_t len = 8; uint8_t buf[8] = {0}; };
enum { CAN1 = 0, CAN2 = 1, RX_SIZE_256, TX_SIZE_16 };
void busWrite(int bus, const CAN_message_t& m);
bool busRead(int bus, CAN_message_t& m);
template <int BUS, int R, int T> struct FlexCAN_T4 {
  void begin() {}
  void setBaudRate(int) {}
  int write(const CAN_message_t& m) { busWrite(BUS, m); return 1; }
  int read(CAN_message_t& m) { return busRead(BUS, m); }
};
