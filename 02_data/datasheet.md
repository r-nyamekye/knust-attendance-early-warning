# Datasheet

| Item | OULAD (public) | KNUST (primary) |
|---|---|---|
| Source | Open University (via official authors' Figshare archive, https://doi.org/10.6084/m9.figshare.5081998; original OU page returned HTTP 404 on 2026-12-05) | ESP32 tap logs + consented course records, one course |
| Licence or permission | CC-BY 4.0. Cite Kuzilek et al. (2017) | Department letter, lecturer and registry permission, consent (CHECK dates) |
| Version and access date | Accessed 2026-12-05; `anonymisedData.zip` (44.58 MB); MD5 `7412686fd77cf0e0ee1e8c3e9b354308` | Semester CHECK |
| Unit | Enrolment (student, module, presentation) | Student in the course |
| Label | Fail = 1, Pass or Distinction = 0, Withdrawn removed (as in the baseline) | CA total below the pass line (CHECK) |
| Where it lives | 02_data/raw (never committed) | 02_data/raw/knust on the data steward's encrypted drive (never committed) |
| Sharing tier | Not redistributed. Scripts fetch it | Tier 1 summaries. Tier 2 feature file only for box-6 consenters |

Log every download and every change below, with the date.

- **2026-12-05:** Original Open University page (`https://research.stem.open.ac.uk/ouanalyse/dataset/`) and `http://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip` returned HTTP 404. Downloaded `anonymisedData.zip` (44.58 MB) from the OULAD authors' official Figshare deposit (`https://doi.org/10.6084/m9.figshare.5081998`, direct file `https://ndownloader.figshare.com/files/8606371`). Verified MD5 `7412686fd77cf0e0ee1e8c3e9b354308` matches Figshare API `computed_md5` identically on both Google Colab and Windows. Unzipped all 7 CSVs into `02_data/raw` (22,437 non-withdrawn enrolments, failure rate 0.314). Licence CC-BY 4.0 (Kuzilek et al., 2017).