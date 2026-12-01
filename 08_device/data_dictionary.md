# Device data dictionary

| File on the SD card | Column | Meaning |
|---|---|---|
| taps.csv | tag_hash | First 16 hex characters of SHA-256(salt + UID). The raw UID is never stored |
| taps.csv | tap_time | Time from the DS3231 clock, ISO 8601, Ghana time (UTC+0) |
| taps.csv | device_id | From config.txt, for example ESP32-01 |
| taps.csv | phase | enrol, alpha, beta or measure. Only measure rows reach results |
| taps.csv | battery_v | Battery reading (18650 option only, otherwise about 0) |
| health.csv | time, uptime_s, battery_v, rtc_temp_c, sd_ok, reader_ok, taps_since_boot, free_heap, phase | Device health every 10 minutes. No user data |

The converter 08_device/tools/sd_to_taps.py adds session_id from sessions.csv and writes the data-contract file.
