"""Build OULAD feature tables as released and cutoff-first, at every cutoff in the settings file.

Run: python 04_src/02_prepare_oulad.py
Output: 02_data/processed/oulad_{released|cutoff}_d{14|28}.csv
"""
from common import cli_config, data_dir, next_step, say
from features_oulad import build, load_tables


def main():
    cfg = cli_config()
    t = load_tables(data_dir(cfg), cfg["oulad"]["vle_chunk_rows"])
    out = cfg["paths"]["processed"]
    for cutoff in cfg["oulad"]["cutoffs"]:
        for timing in ["released", "cutoff"]:
            df = build(t, cutoff, timing)
            path = out / f"oulad_{timing}_d{cutoff}.csv"
            df.to_csv(path, index=False)
            say(f"  {path.name}: {len(df)} enrolments, failure rate {df['failed'].mean():.3f}")
    next_step("python 04_src/03_split_check.py")


if __name__ == "__main__":
    main()
