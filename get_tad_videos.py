"""get_tad_videos.py: download chosen videos from the TAD zip without the whole 4.5 GB.

Written by an AI assistant (Claude).

TAD (Traffic Accidents Detection benchmark) is one big zip on Google Drive.
A zip keeps a table of contents at its end that says where each file starts,
and Google Drive allows downloading any byte range of a file. So this script
reads the table of contents, then downloads and unzips only the videos in the
folder you choose. Each file is checked against the zip's CRC-32 checksum.

    python get_tad_videos.py                                  # the 16 normal videos in test/normal
    python get_tad_videos.py --folder TAD-benchmark/train/normal --out ~/collision-data/tad_normal_train

Terms: research use only, cite the TAD paper, never upload the videos.
Keep the output outside OneDrive (big videos would sync to the cloud).
"""

import argparse
import re
import struct
import urllib.request
import zlib
from pathlib import Path

FILE_ID = "14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26"   # TAD-benchmark.zip on the authors' Google Drive
HEADERS = {"User-Agent": "Mozilla/5.0"}


def download_url():
    """Google asks to confirm big downloads; read the confirm link from that page."""
    page = urllib.request.urlopen(urllib.request.Request(
        f"https://drive.google.com/uc?export=download&id={FILE_ID}", headers=HEADERS), timeout=60).read().decode()
    uuid = re.search(r'name="uuid" value="([^"]+)"', page)
    url = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t"
    return url + (f"&uuid={uuid.group(1)}" if uuid else "")


def open_range(url, start, end):
    req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=120)


def read_range(url, start, end):
    with open_range(url, start, end) as r:
        return r.read()


def table_of_contents(url):
    """[{name, crc, csize, offset, method}] for every file in the zip."""
    with open_range(url, 0, 0) as r:
        total = int(r.headers["Content-Range"].split("/")[1])
    tail = read_range(url, max(0, total - 1_000_000), total - 1)
    end = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[end + 12:end + 20])
    if 0xFFFFFFFF in (cd_size, cd_off):   # big zip: real numbers are in the zip64 record
        z = tail.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", tail[z + 40:z + 56])
    cd = read_range(url, cd_off, cd_off + cd_size - 1)
    entries, p = [], 0
    while cd[p:p + 4] == b"PK\x01\x02":
        flag, method = struct.unpack("<HH", cd[p + 8:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        n, e, c = struct.unpack("<HHH", cd[p + 28:p + 34])
        offset, = struct.unpack("<I", cd[p + 42:p + 46])
        extra, q = cd[p + 46 + n:p + 46 + n + e], 0
        while q + 4 <= len(extra):   # zip64 sizes/offsets live in extra field 1
            hid, hs = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hs // 8), extra[q + 4:q + 4 + 8 * (hs // 8)]))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = vals.pop(0)
            q += 4 + hs
        name = cd[p + 46:p + 46 + n].decode("utf-8" if flag & 0x800 else "cp437", "replace")
        entries.append({"name": name, "crc": crc, "csize": csize, "offset": offset, "method": method})
        p += 46 + n + e + c
    return entries


def fetch(url, entry, out_path):
    """Download one zip entry, unzip it as it arrives, and check its checksum."""
    header = read_range(url, entry["offset"], entry["offset"] + 29)
    n, e = struct.unpack("<HH", header[26:30])
    start = entry["offset"] + 30 + n + e
    inflater = zlib.decompressobj(-15) if entry["method"] == 8 else None
    crc = 0
    tmp = out_path.with_suffix(".part")
    with open_range(url, start, start + entry["csize"] - 1) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            data = inflater.decompress(chunk) if inflater else chunk
            crc = zlib.crc32(data, crc)
            f.write(data)
        if inflater:
            data = inflater.flush()
            crc = zlib.crc32(data, crc)
            f.write(data)
    if crc != entry["crc"]:
        tmp.unlink()
        raise IOError(f"{out_path.name}: checksum mismatch, download damaged")
    tmp.replace(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", default="TAD-benchmark/test/normal", help="folder inside the zip")
    p.add_argument("--out", default=str(Path.home() / "collision-data" / "tad_normal"),
                   help="where to save (default: collision-data/tad_normal in your home folder)")
    args = p.parse_args()

    url = download_url()
    wanted = [e for e in table_of_contents(url)
              if e["name"].rsplit("/", 1)[0] == args.folder.rstrip("/") and not e["name"].endswith("/")]
    if not wanted:
        raise SystemExit(f"No files in {args.folder}")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} files, {sum(e['csize'] for e in wanted) / 1e6:.0f} MB -> {out}")
    for i, e in enumerate(wanted, 1):
        path = out / e["name"].rsplit("/", 1)[1]
        if path.exists():
            print(f"  [{i}/{len(wanted)}] {path.name} already here")
            continue
        fetch(url, e, path)
        print(f"  [{i}/{len(wanted)}] {path.name} {path.stat().st_size / 1e6:.1f} MB, checksum OK")


if __name__ == "__main__":
    main()
