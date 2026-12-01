"""Fetch OULAD at run time from its source and check the MD5. The data are never committed to GitHub.

Run: python 04_src/01_get_data.py
Output: 02_data/raw/*.csv and a line in 02_data/datasheet.md.
If the download is blocked on your network, download the zip in a browser from the source page,
put it in 02_data/raw/, and run this script again: it will check and unzip the file you placed.
"""
import hashlib
import urllib.request
import zipfile

from common import cli_config, next_step, say, stop

FILES = ["studentInfo.csv", "assessments.csv", "studentAssessment.csv", "studentRegistration.csv",
         "studentVle.csv", "courses.csv", "vle.csv"]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    cfg = cli_config()
    raw = cfg["paths"]["raw"]
    zpath = raw / "anonymisedData.zip"
    if all((raw / f).exists() for f in FILES):
        say("OULAD files already present.")
        next_step("python 04_src/02_prepare_oulad.py")
        return
    if not zpath.exists():
        say(f"Downloading OULAD from {cfg['oulad']['zip_url']} ...")
        try:
            urllib.request.urlretrieve(cfg["oulad"]["zip_url"], zpath)
        except Exception as err:  # network blocked or link moved
            stop(f"Download failed ({err}). Open {cfg['oulad']['source_page']} in a browser, download the zip, "
                 f"save it as {zpath} and run this script again.")
    got = md5(zpath)
    want = str(cfg["oulad"]["md5"]).lower()
    if want in ("check", "", "none"):
        say(f"MD5 of your zip: {got}. Copy the MD5 from the source page into config.yaml (oulad.md5) and compare.")
    elif got != want:
        stop(f"MD5 mismatch: got {got}, expected {want}. Delete the zip and download it again.")
    else:
        say("MD5 matches the source page.")
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = name.split("/")[-1]
            if base in FILES:
                with z.open(name) as src, open(raw / base, "wb") as dst:
                    dst.write(src.read())
    say("Unzipped: " + ", ".join(f for f in FILES if (raw / f).exists()))
    with open(cfg["paths"]["raw"].parent / "datasheet.md", "a", encoding="utf-8") as f:
        f.write(f"\n- OULAD zip MD5 {got}, unzipped to 02_data/raw. Licence CC-BY 4.0 (Kuzilek et al., 2017).\n")
    next_step("python 04_src/02_prepare_oulad.py --config 03_configs/config.yaml  (set mode: real first)")


if __name__ == "__main__":
    main()
