#include <Wire.h>
#include <MPU6050.h>
#include <math.h>

MPU6050 mpu;

unsigned long lastTime = 0;
float pitch = 0, roll = 0, yaw = 0;
const float alpha = 0.98; // Complementary filter weight

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22); // SDA, SCL

  Serial.println("Initializing MPU6050...");
  mpu.initialize();

  if (mpu.testConnection()) {
    Serial.println("MPU6050 connection successful");
  } else {
    Serial.println("MPU6050 connection failed");
    while (1); // Halt
  }

  lastTime = millis();
}

void loop() {
  int16_t ax_raw, ay_raw, az_raw;
  int16_t gx_raw, gy_raw, gz_raw;

  mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);

  float ax = ax_raw / 16384.0;
  float ay = ay_raw / 16384.0;
  float az = az_raw / 16384.0;

  float gx = gx_raw / 131.0;
  float gy = gy_raw / 131.0;
  float gz = gz_raw / 131.0;

  unsigned long now = millis();
  float dt = (now - lastTime) / 1000.0;
  lastTime = now;

  // Accelerometer angle estimates
  float pitch_acc = atan2(ay, az) * 180.0 / PI;
  float roll_acc = atan2(-ax, sqrt(ay * ay + az * az)) * 180.0 / PI;

  // Complementary filter for pitch and roll
  pitch = alpha * (pitch + gx * dt) + (1 - alpha) * pitch_acc;
  roll = alpha * (roll + gy * dt) + (1 - alpha) * roll_acc;

  // Yaw from gyro only (drifts over time)
  yaw += gz * dt;

  // Optional: wrap yaw to 0–360
  if (yaw > 360) yaw -= 360;
  if (yaw < 0) yaw += 360;

  // Serial output in required format
  Serial.print("$");
  Serial.print(pitch, 1); Serial.print(",");
  Serial.print(roll, 1); Serial.print(",");
  Serial.print(yaw, 1);
  Serial.println("#");

  delay(20); // ~50 Hz update rate
}
