# 08_device

Files for the offline attendance logger. The full plan and method are in Appendix B: Device Build and Field Test Guide.

| File | Use |
|---|---|
| firmware/attendance_logger/attendance_logger.ino | Device firmware (Arduino IDE, board "ESP32 Dev Module") |
| config_example.txt | Copy to the SD card as config.txt. The data steward writes the real salt. Never commit it |
| tools/sd_to_taps.py | Device taps.csv to the data-contract taps.csv (adds session_id) |
| tools/enrol_to_roster.py | Issuing session to roster.csv |
| tools/hash_check.py | Bench check of the hashing rule with a test salt |
| parts_list.csv, requirements_to_tests.csv | Plan (forms A1 and A3) |
| build_log.md, defect_log.csv, versions.md, daily_field_check.md | Records kept during the build and field work |
| data_dictionary.md, local_data_register.md | What each device file holds and its only role |

Only rows with phase = measure ever reach results. Never invent, edit or top up device logs.
