# Rebuild the submitted PestCLEF system and write outputs/submission_kg.csv.
# Expects data/PestCLEF-2026_{train,dev,test}.json and data/EPOP_documents/{train,dev,test}/*.txt
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python scripts/graph_boost.py
python scripts/graph_boost.py --test
python scripts/validate_submission.py outputs/submission_kg.csv
