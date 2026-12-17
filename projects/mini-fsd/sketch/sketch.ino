// SPDX-License-Identifier: MPL-2.0
//
// mini-fsd: shows the robot's driving mode on the LED matrix and the first RGB LED.
// Python sends Bridge.notify("set_mode", code): 0 MANUAL, 1 FSD, 2 ARRIVED, 3 BLOCKED, 4 STOPPED.

#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>

Arduino_LED_Matrix matrix;

const uint32_t MATRIX_START_MS = 30000;  // the board shows its boot logo for ~20-30 s: don't touch the matrix before that

volatile int pendingMode = 0;            // written by the Bridge handler, applied in loop()
int shownMode = -1;
bool matrixReady = false;

// 8 rows x 13 columns, brightness 0..7. Glyphs are 7 rows tall, centred.
#define _ 0
#define X 7
const uint8_t GLYPHS[5][104] = {
  { // 0 MANUAL: M
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,X,_,_,_,_,_,X,_,_,_,
    _,_,_,X,X,_,_,_,X,X,_,_,_,
    _,_,_,X,_,X,_,X,_,X,_,_,_,
    _,_,_,X,_,_,X,_,_,X,_,_,_,
    _,_,_,X,_,_,_,_,_,X,_,_,_,
    _,_,_,X,_,_,_,_,_,X,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_ },
  { // 1 FSD: A (autonomous)
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,X,_,X,_,_,_,_,_,
    _,_,_,_,X,_,_,_,X,_,_,_,_,
    _,_,_,_,X,X,X,X,X,_,_,_,_,
    _,_,_,X,_,_,_,_,_,X,_,_,_,
    _,_,_,X,_,_,_,_,_,X,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_ },
  { // 2 ARRIVED: check mark
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,X,_,
    _,_,_,_,_,_,_,_,_,_,X,_,_,
    _,_,_,_,_,_,_,_,_,X,_,_,_,
    _,_,X,_,_,_,_,_,X,_,_,_,_,
    _,_,_,X,_,_,_,X,_,_,_,_,_,
    _,_,_,_,X,_,X,_,_,_,_,_,_,
    _,_,_,_,_,X,_,_,_,_,_,_,_ },
  { // 3 BLOCKED: !
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_ },
  { // 4 STOPPED: X
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,X,_,_,_,X,_,_,_,_,
    _,_,_,_,_,X,_,X,_,_,_,_,_,
    _,_,_,_,_,_,X,_,_,_,_,_,_,
    _,_,_,_,_,X,_,X,_,_,_,_,_,
    _,_,_,_,X,_,_,_,X,_,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_,
    _,_,_,_,_,_,_,_,_,_,_,_,_ }
};
#undef _
#undef X

// RGB LED 1 is active-low (LOW = on). Colours per mode: R, G, B
const bool COLOURS[5][3] = {
  {0, 0, 1},  // MANUAL  blue
  {0, 1, 0},  // FSD     green
  {0, 1, 1},  // ARRIVED cyan
  {1, 1, 0},  // BLOCKED yellow
  {1, 0, 0},  // STOPPED red
};

void set_mode(int code) {  // called from the Bridge: just remember it
  if (code >= 0 && code <= 4) pendingMode = code;
}

void showMode(int m) {
  digitalWrite(LED1_R, COLOURS[m][0] ? LOW : HIGH);
  digitalWrite(LED1_G, COLOURS[m][1] ? LOW : HIGH);
  digitalWrite(LED1_B, COLOURS[m][2] ? LOW : HIGH);
  if (matrixReady) matrix.draw(GLYPHS[m]);
  Serial.print("mode ");
  Serial.println(m);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED1_R, OUTPUT);
  pinMode(LED1_G, OUTPUT);
  pinMode(LED1_B, OUTPUT);
  Bridge.begin();
  Bridge.provide("set_mode", set_mode);
}

void loop() {
  if (!matrixReady && millis() > MATRIX_START_MS) {
    matrix.begin();
    matrix.setGrayscaleBits(3);
    matrix.clear();
    matrixReady = true;
    shownMode = -1;  // force a redraw
  }
  int m = pendingMode;
  if (m != shownMode) {
    shownMode = m;
    showMode(m);
  }
  delay(20);
}
