# Rebuilding the selector-repair rows

The label files hold no HTML. These steps rebuild every row, including its pruned HTML snippet, and check it byte
for byte against the `row_sha256` in the label.

Needs: Python 3.14 (what we used), about 1.2 GB of disk for SWDE (207 MB of archives, about 906 MB unpacked for
150 pages per site), and internet access for the Wayback Machine.

1. Get the code (the selector-repair repository) and install it:

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
   ```

2. Download SWDE from the pinned mirror (github.com/woailaosang/swde, commit
   e9b60dbbcb899d70e813e8b899b84e3540d540da) and unpack the first 150 pages per site. The download step checks
   every archive's git blob hash:

   ```
   .venv\Scripts\python scripts\fetch_swde.py --confirm
   .venv\Scripts\python scripts\extract_swde.py --extract
   ```

   On Windows the scripts use the built-in curl.exe and tar.exe.

3. Put the label files (`train.jsonl`, `val_*.jsonl`, `test_*.jsonl`) in one folder and rebuild:

   ```
   .venv\Scripts\python scripts\rebuild_dataset.py rebuild --labels <label folder> --out <output folder> --fetch
   ```

   `--fetch` downloads each needed Wayback capture (`https://web.archive.org/web/<timestamp>id_/<url>`, at most
   1 request per second) into `data/raw/wayback/` and reuses it on later runs. Without `--fetch` only cached
   captures are used.

4. Read the summary. For each file the script prints how many rows are `ok` (byte-identical to the original row),
   `differs`, or `page_unavailable` (a capture is no longer available). The exit code is 0 only if every row is
   `ok`. The output folder holds the full rows in the same JSONL format as our row files (`drift.schema.Row`).

Scoring a prediction uses the full redesigned page, not the snippet: `drift.build.score_prediction` rebuilds SWDE
pages the same way, and real pages come from the same Wayback cache.
