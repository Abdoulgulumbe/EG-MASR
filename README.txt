EG-MASR - experiment code
=========================

WHAT THIS DOES
This program rebuilds the whole EG-MASR experiment from the paper:
  1. downloads the public SciFact dataset (claims + 5,183 scientific abstracts)
  2. searches the abstracts for each claim (TF-IDF)
  3. checks whether the evidence supports the claim:
       - the original word-based method from the paper, and
       - an improved method that uses a ready-made fact-checking (NLI) AI model
  4. runs all baselines (Random, Majority, Retrieval-Only, Keyword-Cue,
     Naive Bayes, Logistic Regression, Linear SVM) and the ablation study
  5. runs the reproducibility checker on the retrieved papers
  6. saves every table, figure and number needed for the paper

WHAT YOU NEED
  - A Windows, Mac or Linux computer with internet
  - Python 3.10 or newer (from python.org; on Windows tick "Add python.exe to PATH")
  - About 3 GB of free disk space (about 1.5 GB is downloaded the first time)

HOW TO RUN (Windows)
  1. Unzip this folder somewhere simple, e.g. C:\EG-MASR_code
  2. Double-click  run_windows.bat
  3. Wait. First run: about 20-40 minutes (mostly downloading and the AI model step).
     A black window shows progress. Do not close it until it says "Finished".

HOW TO RUN (Mac / Linux)
  Open a terminal in this folder and type:   bash run_mac_linux.sh

WHAT TO SEND BACK
  Zip the folder called  outputs  and send it. It contains:
    results.md / results.json   - all numbers
    tables/                     - CSV tables
    figures/                    - all figures for the paper
    explanations.jsonl          - the evidence trace for every claim
    repro_annotation_sheet.csv  - see "Optional" below

IF SOMETHING GOES WRONG
  - "Could not download SciFact": open this link in a browser,
      https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
    save the file into the "data" folder here, and run again.
  - If the AI model cannot be installed or downloaded, the program
    automatically continues with the word-based method only.
    You can also force this with:  python egmasr.py run --no-nli
  - Running it again is safe: the slow AI step is saved in the "cache" folder.
  - Quick test (2-5 minutes, small sample, NOT for the paper):
      python egmasr.py run --quick

OPTIONAL: CHECK THE REPRODUCIBILITY DETECTOR BY HAND
  The paper says the detector was checked against hand-labelled documents.
  Open outputs/repro_annotation_sheet.csv in Excel. For each of the 30 abstracts,
  read the text and put 1 (present) or 0 (absent) in every "manual_" column.
  Save it (keep CSV format), then run:
      python egmasr.py validate-repro
  The agreement scores are saved in outputs/tables/repro_validation.csv.

All randomness is fixed (seed 42), so running it again gives the same results.
