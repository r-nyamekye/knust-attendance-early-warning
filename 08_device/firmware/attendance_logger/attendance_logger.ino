/*
  Offline class-attendance logger: ESP32 DevKit v1 (ESP32-WROOM-32) + RC522 + DS3231 + microSD.

  What it does
  - Reads a study tag (ISO 14443A, 13.56 MHz) and hashes its UID with a salt ON THE DEVICE.
    The raw UID is never written anywhere.
  - Writes one line per tap to /taps.csv:  tag_hash,tap_time,device_id,phase,battery_v
  - Writes one health line every 10 minutes to /health.csv (no user data).
  - Wi-Fi and Bluetooth stay OFF. Data leave the device only on the SD card, carried by the data steward.

  Wiring (two separate SPI buses, so the SD card never shares a bus with the reader):
    RC522  (VSPI): SCK 18, MISO 19, MOSI 23, SS 5, RST 4, 3.3 V only (the RC522 is not 5 V tolerant)
    microSD (HSPI pins remapped): SCK 14, MISO 27, MOSI 13, CS 25  (GPIO 12 avoided: it is a boot strapping pin)
    DS3231 (I2C): SDA 21, SCL 22
    Buzzer 32, status LED 2 (on board), battery sense 34 through a 100k/100k divider (18650 option only)

  Settings come from /config.txt on the SD card (one key=value per line):
    device_id=ESP32-01
    phase=alpha            (enrol, alpha, beta or measure. Only measure rows ever reach results)
    salt=<32 hex characters, written by the data steward, never shared>

  Libraries (Arduino IDE, Library Manager): MFRC522 (GithubCommunity), RTClib (Adafruit).
  Board: "ESP32 Dev Module" from the esp32 boards package by Espressif (CHECK the version you install).
  Build status: NOT compiled on real hardware in the starter build. Syntax-checked against stub headers only.
*/
#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include <Wire.h>
#include <WiFi.h>
#include <MFRC522.h>
#include <RTClib.h>
#include "mbedtls/sha256.h"

static const int RC_SS = 5, RC_RST = 4;
static const int SD_SCK = 14, SD_MISO = 27, SD_MOSI = 13, SD_CS = 25;
static const int BUZZER = 32, LED = 2, BATT_ADC = 34;
static const uint32_t DEBOUNCE_MS = 10000;      // same tag within 10 s counts once
static const uint32_t HEALTH_EVERY_MS = 600000; // 10 minutes

SPIClass sdSpi(HSPI);
MFRC522 reader(RC_SS, RC_RST);
RTC_DS3231 rtc;

String deviceId = "ESP32-XX";
String phase = "alpha";
uint8_t salt[16];
bool saltOk = false, sdOk = false, rtcOk = false;
String lastHash = "";
uint32_t lastTapMs = 0, lastHealthMs = 0, tapsToday = 0;

int hexVal(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

void beep(int times, int ms) {
  for (int i = 0; i < times; i++) {
    digitalWrite(BUZZER, HIGH); digitalWrite(LED, HIGH); delay(ms);
    digitalWrite(BUZZER, LOW); digitalWrite(LED, LOW); delay(ms);
  }
}

void readConfig() {
  File f = SD.open("/config.txt", FILE_READ);
  if (!f) return;
  while (f.available()) {
    String line = f.readStringUntil('\n');
    line.trim();
    int eq = line.indexOf('=');
    if (eq < 0) continue;
    String key = line.substring(0, eq), val = line.substring(eq + 1);
    if (key == "device_id") deviceId = val;
    else if (key == "phase" && (val == "enrol" || val == "alpha" || val == "beta" || val == "measure")) phase = val;
    else if (key == "salt" && val.length() == 32) {
      saltOk = true;
      for (int i = 0; i < 16; i++) {
        int hi = hexVal(val[2 * i]), lo = hexVal(val[2 * i + 1]);
        if (hi < 0 || lo < 0) { saltOk = false; break; }
        salt[i] = (uint8_t)(hi * 16 + lo);
      }
    }
  }
  f.close();
}

// Salted SHA-256 of the UID, first 16 hex characters. Same rule as 08_device/tools/hash_check.py.
String hashUid(const uint8_t *uid, uint8_t len) {
  uint8_t out[32];
  mbedtls_sha256_context ctx;
  mbedtls_sha256_init(&ctx);
  mbedtls_sha256_starts(&ctx, 0);
  mbedtls_sha256_update(&ctx, salt, sizeof(salt));
  mbedtls_sha256_update(&ctx, uid, len);
  mbedtls_sha256_finish(&ctx, out);
  mbedtls_sha256_free(&ctx);
  char hex[17];
  for (int i = 0; i < 8; i++) sprintf(hex + 2 * i, "%02x", out[i]);
  hex[16] = 0;
  return String(hex);
}

String isoNow() {
  if (!rtcOk) return String("1970-01-01T00:00:00");
  DateTime t = rtc.now();
  char buf[20];
  snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d", t.year(), t.month(), t.day(), t.hour(), t.minute(), t.second());
  return String(buf);
}

float batteryVolts() {
  // 18650 option: 100k/100k divider on GPIO 34. With a USB power bank this reads about 0 and is ignored.
  return analogReadMilliVolts(BATT_ADC) * 2.0f / 1000.0f;
}

bool appendLine(const char *path, const String &header, const String &line) {
  bool isNew = !SD.exists(path);
  File f = SD.open(path, FILE_APPEND);
  if (!f) return false;
  if (isNew) f.println(header);
  f.println(line);
  f.flush();
  f.close();
  return true;
}

bool readerAlive() {
  byte v = reader.PCD_ReadRegister(MFRC522::VersionReg);
  return v == 0x91 || v == 0x92 || v == 0x88;  // genuine and common clone version codes
}

void writeHealth() {
  String line = isoNow() + "," + String(millis() / 1000) + "," + String(batteryVolts(), 2) + "," +
                String(rtcOk ? rtc.getTemperature() : -99.0, 1) + "," + String(sdOk ? 1 : 0) + "," +
                String(readerAlive() ? 1 : 0) + "," + String(tapsToday) + "," + String(ESP.getFreeHeap()) + "," + phase;
  appendLine("/health.csv", "time,uptime_s,battery_v,rtc_temp_c,sd_ok,reader_ok,taps_since_boot,free_heap,phase", line);
}

void setup() {
  Serial.begin(115200);
  pinMode(BUZZER, OUTPUT); pinMode(LED, OUTPUT);
  WiFi.mode(WIFI_OFF);
  btStop();
  Wire.begin(21, 22);
  rtcOk = rtc.begin();
  sdSpi.begin(SD_SCK, SD_MISO, SD_MOSI, SD_CS);
  sdOk = SD.begin(SD_CS, sdSpi, 4000000);       // 4 MHz: slow is safe on long jumper wires
  if (sdOk) readConfig();
  SPI.begin(18, 19, 23, RC_SS);
  reader.PCD_Init();
  if (!sdOk || !rtcOk || !saltOk || !readerAlive()) {
    Serial.printf("START FAILED sd=%d rtc=%d salt=%d reader=%d\n", sdOk, rtcOk, saltOk, readerAlive());
    while (true) beep(3, 150), delay(2000);     // three beeps every 2 s: do not use the device
  }
  Serial.println("Ready: " + deviceId + " phase=" + phase);
  writeHealth();
  beep(1, 300);
}

void loop() {
  if (millis() - lastHealthMs > HEALTH_EVERY_MS) {
    lastHealthMs = millis();
    if (!readerAlive()) reader.PCD_Init();
    writeHealth();
  }
  if (!reader.PICC_IsNewCardPresent() || !reader.PICC_ReadCardSerial()) return;
  String h = hashUid(reader.uid.uidByte, reader.uid.size);
  reader.PICC_HaltA();
  if (h == lastHash && millis() - lastTapMs < DEBOUNCE_MS) return;  // a double tap counts once
  lastHash = h; lastTapMs = millis();
  String line = h + "," + isoNow() + "," + deviceId + "," + phase + "," + String(batteryVolts(), 2);
  if (appendLine("/taps.csv", "tag_hash,tap_time,device_id,phase,battery_v", line)) {
    tapsToday++;
    beep(1, 80);                                 // one short beep: tap saved
  } else {
    beep(2, 300);                                // two long beeps: NOT saved, tell the field lead
  }
}
