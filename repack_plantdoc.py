#!/usr/bin/env python3
"""
Repack PlantDoc.zip for Kaggle upload.
Fixes:
  1. Filenames longer than 248 bytes
  2. Forbidden characters: ? & = % # + and others
  3. Updates _annotations.csv to match new filenames
"""
import zipfile
import hashlib
import os
import csv
import io
import re

SRC = "/home/syedhasnainnaqvi/Documents/Agriculture_tool/dataset/PlantDoc.zip"
DST = "/home/syedhasnainnaqvi/Documents/Agriculture_tool/dataset/PlantDoc_kaggle.zip"

# Characters forbidden by Kaggle in zip entry names
FORBIDDEN_RE = re.compile(r'[?&=%#+\[\]{}|\\^~`<>!@$*:;"\']')


def sanitize_name(name, limit=200):
    """Sanitize a zip entry name: remove forbidden chars, shorten if needed."""
    parts = name.split("/", 1)
    if len(parts) == 2:
        prefix = parts[0] + "/"
        fname = parts[1]
    else:
        prefix = ""
        fname = parts[0]

    # Don't touch directory-only entries
    if not fname:
        return name

    stem, ext = os.path.splitext(fname)

    # Replace forbidden characters with underscores
    clean_stem = FORBIDDEN_RE.sub("_", stem)
    # Also replace %XX URL-encoded sequences
    clean_stem = re.sub(r'%[0-9A-Fa-f]{2,}', '_', clean_stem)
    # Collapse multiple underscores
    clean_stem = re.sub(r'_+', '_', clean_stem)
    # Strip leading/trailing underscores
    clean_stem = clean_stem.strip("_")

    new_name = f"{prefix}{clean_stem}{ext}"

    # If still too long, hash-truncate
    if len(new_name.encode("utf-8")) > limit:
        h = hashlib.md5(name.encode()).hexdigest()[:16]
        safe = clean_stem[:80].rstrip("_")
        new_name = f"{prefix}{safe}_{h}{ext}"

    return new_name


def main():
    print(f"📦 Source: {SRC}")
    print(f"📦 Output: {DST}")

    if not os.path.exists(SRC):
        print(f"❌ {SRC} not found!")
        return

    renamed_count = 0
    basename_map = {}  # old_basename -> new_basename

    with zipfile.ZipFile(SRC, "r") as zin, \
         zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:

        # First pass: build the full rename map (needed for CSV updates)
        rename_map = {}
        for info in zin.infolist():
            old = info.filename
            new = sanitize_name(old)
            rename_map[old] = new
            if old != new:
                old_base = old.split("/")[-1]
                new_base = new.split("/")[-1]
                basename_map[old_base] = new_base

        print(f"   Total entries: {len(rename_map)}")
        print(f"   Files to rename: {len(basename_map)}")

        # Second pass: write files, updating CSVs
        for info in zin.infolist():
            old = info.filename
            new = rename_map[old]
            data = zin.read(old)

            # Update annotation CSVs to use new filenames
            if old.endswith("_annotations.csv"):
                text = data.decode("utf-8")
                reader = csv.DictReader(io.StringIO(text))
                fields = [f for f in reader.fieldnames if f is not None]
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for row in reader:
                    fname = row.get("filename", "")
                    if fname in basename_map:
                        row["filename"] = basename_map[fname]
                    writer.writerow(row)
                data = buf.getvalue().encode("utf-8")

            zout.writestr(new, data)

            if old != new:
                renamed_count += 1

    src_mb = os.path.getsize(SRC) / 1e6
    dst_mb = os.path.getsize(DST) / 1e6

    print(f"\n✅ Done!")
    print(f"   Original:  {src_mb:.1f} MB")
    print(f"   Repacked:  {dst_mb:.1f} MB")
    print(f"   Renamed:   {renamed_count} files")

    # Verify no forbidden chars or long names remain
    print(f"\n🔍 Verifying {DST}...")
    issues = 0
    with zipfile.ZipFile(DST, "r") as z:
        for name in z.namelist():
            if FORBIDDEN_RE.search(name):
                print(f"   ❌ FORBIDDEN CHAR: {name}")
                issues += 1
            if len(name.encode("utf-8")) > 248:
                print(f"   ❌ TOO LONG ({len(name.encode('utf-8'))}B): {name}")
                issues += 1

    if issues == 0:
        print(f"   ✅ All entries are Kaggle-safe!")
    else:
        print(f"   ❌ {issues} issues remain!")

    print(f"\n📥 Upload to Kaggle: {DST}")


if __name__ == "__main__":
    main()
