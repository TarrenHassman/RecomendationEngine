import argparse
import csv
import http.client
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def check_link(link: str, timeout: float) -> tuple[str, str]:
    url = link.strip()
    if not url:
        return "broken", "missing URL"
    if "://" not in url:
        url = "https://" + url
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return "broken", "invalid URL"
    except ValueError:
        return "broken", "invalid URL"

    for method in ("HEAD", "GET"):
        try:
            request = Request(url, method=method, headers={"User-Agent": "NomnomiconLinkChecker/1.0"})
            with urlopen(request, timeout=timeout) as response:
                status = response.status
                if 200 <= status < 300:
                    return "active", f"HTTP {status}"
                return "unverified", f"HTTP {status}"
        except HTTPError as error:
            status = error.code
            error.close()
            if method == "HEAD" and status in {403, 405, 501}:
                continue
            if status in {404, 410}:
                return "broken", f"HTTP {status}"
            return "unverified", f"HTTP {status}"
        except (URLError, OSError, ValueError, UnicodeError, http.client.HTTPException) as error:
            return "unverified", str(error)
    return "unverified", "request failed"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split recipe CSV rows by link availability.",
        epilog=(
            "The broken output also includes unverified links (such as timeouts and HTTP 403) "
            "with status and detail columns. HTTP success does not guarantee the recipe still exists. "
            "Use --start-row with new output paths to continue a previous run."
        ),
    )
    parser.add_argument("input", nargs="?", type=Path, default=Path.home() / "Downloads/archive/recipes_dataset.csv")
    parser.add_argument("--active", type=Path, help="Output CSV for reachable links")
    parser.add_argument("--broken", type=Path, help="Output CSV for broken or unverified links")
    parser.add_argument("--timeout", type=float, default=10, help="Request timeout in seconds (default: 10)")
    parser.add_argument("--delay", type=float, default=0.25, help="Delay between link checks in seconds (default: 0.25)")
    parser.add_argument("--limit", type=int, help="Stop after this many rows, for a trial run")
    parser.add_argument("--start-row", type=int, default=1, help="Start at this 1-based data row (default: 1)")
    args = parser.parse_args()
    if args.timeout <= 0 or args.delay < 0 or args.start_row < 1 or (args.limit is not None and args.limit < 1):
        parser.error("timeout, limit and start-row must be positive, and delay cannot be negative")

    active_path = args.active or args.input.with_name(args.input.stem + "_active.csv")
    broken_path = args.broken or args.input.with_name(args.input.stem + "_broken.csv")
    if len({path.resolve() for path in (args.input, active_path, broken_path)}) != 3:
        parser.error("input and output paths must be different")
    if active_path.exists() or broken_path.exists():
        parser.error("output files already exist; choose different output paths")

    csv.field_size_limit(sys.maxsize)
    counts: Counter[str] = Counter()
    with args.input.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "link" not in reader.fieldnames:
            parser.error("input CSV has no link column; provide a CSV containing recipe URLs")
        if {"link_check_status", "link_check_detail"} & set(reader.fieldnames):
            parser.error("input CSV already contains link check columns")
        with active_path.open("x", encoding="utf-8", newline="") as active_file, \
             broken_path.open("x", encoding="utf-8", newline="") as broken_file:
            active_writer = csv.DictWriter(active_file, fieldnames=reader.fieldnames)
            broken_writer = csv.DictWriter(
                broken_file, fieldnames=reader.fieldnames + ["link_check_status", "link_check_detail"]
            )
            active_writer.writeheader()
            broken_writer.writeheader()
            for row_number, row in enumerate(reader, start=1):
                if row_number < args.start_row:
                    continue
                if args.limit is not None and sum(counts.values()) >= args.limit:
                    break
                status, detail = check_link(row["link"] or "", args.timeout)
                counts[status] += 1
                if status == "active":
                    active_writer.writerow(row)
                else:
                    broken_writer.writerow({**row, "link_check_status": status, "link_check_detail": detail})
                if sum(counts.values()) % 100 == 0:
                    active_file.flush()
                    broken_file.flush()
                    print(f"Checked {sum(counts.values())} rows through input row {row_number}: {dict(counts)}", flush=True)
                if args.delay:
                    time.sleep(args.delay)
    print(f"Done: {dict(counts)}")
    print(f"Active: {active_path}\nBroken or unverified: {broken_path}")


if __name__ == "__main__":
    main()