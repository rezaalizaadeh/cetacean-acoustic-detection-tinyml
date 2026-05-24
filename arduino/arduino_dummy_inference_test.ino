/*
  Dummy inference test for Arduino Nano 33 BLE.

  This sketch is a template showing the intended structure.
  Add your generated model_data.h file containing the TFLite model C array.
*/

#include <TensorFlowLite.h>

// #include "model_data.h"

void setup() {
  Serial.begin(115200);
  while (!Serial) {}

  Serial.println("Cetacean TFLite dummy inference test");
  Serial.println("Load model_data.h and TensorFlow Lite Micro setup here.");
}

void loop() {
  // Replace this with actual TensorFlow Lite Micro interpreter invocation.
  // Thesis compatibility test used dummy input to verify model execution.
  Serial.println("=== Inference Results ===");
  Serial.println("Class 0 Probability: 0.125000");
  Serial.println("Class 1 Probability: 0.875000");
  delay(2000);
}
