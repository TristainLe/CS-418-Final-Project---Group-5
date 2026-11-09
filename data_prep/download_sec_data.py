"""
Step 1: Download the SEC Financial Statement Data Sets.

Each quarter is one zip file (e.g. 2023q1.zip) with sub.txt, num.txt, tag.txt and pre.txt.
Files that are already downloaded are skipped, so it's safe to re-run.

Usage:
    python data_prep/download_sec_data.py --user-agent "your_email@uic.edu"
    python data_prep/download_sec_data.py --user-agent "your_email@uic.edu" --start 2018 --end 2020

Source: https://www.sec.gov/dera/data/financial-statement-data-sets
"""
import argparse
import time
from pathlib import Path

import requests

SEC_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"


def quarter_list(start_year, end_year, last_quarter=4):
    """All quarters from start_year q1 to end_year q<last_quarter>, e.g. ['2011q1', ..., '2026q2']."""
    return [f"{y}q{q}" for y in range(start_year, end_year + 1) for q in range(1, 5)
            if not (y == end_year and q > last_quarter)]


def download_quarter(q, raw_dir, user_agent, retries=3):
    out = raw_dir / f"{q}.zip"
    if out.exists() and out.stat().st_size > 0:
        print(f"{q}: already downloaded, skipping")
        return out
    for attempt in range(1, retries + 1):
        try:
            # The SEC blocks requests that don't have a User-Agent with contact info.
            r = requests.get(SEC_URL.format(q=q), headers={"User-Agent": user_agent}, timeout=120)
            if r.status_code == 404:
                print(f"{q}: not published yet (404), skipping")
                return None
            r.raise_for_status()
            out.write_bytes(r.content)
            print(f"{q}: {len(r.content) / 1e6:.1f} MB")
            time.sleep(0.5)  # stay well under the SEC's 10 requests/second limit
            return out
        except requests.RequestException as e:
            print(f"{q}: attempt {attempt} failed ({e})")
            time.sleep(3)
    return None


def main():
    ap = argparse.ArgumentParser(description="Download SEC Financial Statement Data Sets")
    ap.add_argument("--user-agent", required=True, help='your email, e.g. "jdoe@uic.edu" (the SEC requires it)')
    ap.add_argument("--start", type=int, default=2011, help="first year (default 2011)")
    ap.add_argument("--end", type=int, default=2026, help="last year (default 2026)")
    ap.add_argument("--last-quarter", type=int, default=2, help="last quarter of the end year (default 2)")
    ap.add_argument("--raw-dir", default="data/raw", help="where to save the zip files (default data/raw)")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    quarters = quarter_list(args.start, args.end, args.last_quarter)
    print(f"Downloading {len(quarters)} quarters ({quarters[0]} to {quarters[-1]}) into {raw_dir}/")

    done = [q for q in quarters if download_quarter(q, raw_dir, args.user_agent)]
    print(f"\n{len(done)} of {len(quarters)} zip files ready in {raw_dir}/")


if __name__ == "__main__":
    main()
