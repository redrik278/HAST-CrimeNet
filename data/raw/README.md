# Raw data

Raw source files are intentionally excluded from version control.

## CrimeDataBD

Official record: <https://data.mendeley.com/datasets/d7vzpcdzcw/4>

Place the Version 4 CSV file under `data/raw/crimedatabd/` and update `configs/data_schema.yaml` if column names differ.

## DMP crime bulletins

Official archive: <https://dmp.gov.bd/crime-data/>

DMP monthly pages may contain image-based tables. Preserve the original files, source URL, access date, hash, transcription status, and reviewer verification. Save the verified machine-readable table as:

`data/raw/dmp/dmp_monthly_verified.csv`

Required columns:

```text
month,administrative_unit,crime_category,count,source_url,verified_by,verification_date
```

Do not automatically treat OCR output as verified evidence.
