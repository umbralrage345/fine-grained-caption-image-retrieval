"""
Download the exact 1,000 Flickr30k test photographs directly from the
HuggingFace Flickr30k zip using HTTP Range requests, and generate 256x256 RGB
thumbnails in demo_assets/thumbs/{i}.jpg matching gallery.json order.
"""
import sys
import os
import json
import struct
import urllib.request
import zlib
from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GALLERY_JSON = ROOT / "demo_assets" / "gallery.json"
THUMBS_DIR = ROOT / "demo_assets" / "thumbs"
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

HF_ZIP_URL = "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip"
CD_OFFSET = 4382962295
CD_SIZE = 7278424

def fetch_range(url, start, end, max_retries=3):
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e

def get_target_entries():
    gallery = json.load(open(GALLERY_JSON))
    target_files = {entry["file"]: idx for idx, entry in enumerate(gallery)}
    print(f"Target images: {len(target_files)}")

    print(f"Fetching remote Central Directory ({CD_SIZE / (1024*1024):.2f} MB)...")
    cd_data = fetch_range(HF_ZIP_URL, CD_OFFSET, CD_OFFSET + CD_SIZE - 1)

    pos = 0
    found_entries = {}
    while pos < len(cd_data):
        if cd_data[pos:pos+4] != b'\x50\x4b\x01\x02':
            break
        (sig, ver_made, ver_need, flags, method, mod_time, mod_date,
         crc, comp_size, uncomp_size, fn_len, extra_len, comment_len,
         disk_num, int_attr, ext_attr, local_hdr_offset) = struct.unpack('<IHHHHHHIIIHHHHHII', cd_data[pos:pos+46])
        
        pos += 46
        fn = cd_data[pos:pos+fn_len].decode('utf-8', errors='ignore')
        pos += fn_len
        extra = cd_data[pos:pos+extra_len]
        pos += extra_len
        pos += comment_len
        
        if local_hdr_offset == 0xFFFFFFFF or comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF:
            epos = 0
            while epos < len(extra):
                ehdr, esize = struct.unpack('<HH', extra[epos:epos+4])
                epos += 4
                edata = extra[epos:epos+esize]
                epos += esize
                if ehdr == 0x0001:
                    idx_q = 0
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack('<Q', edata[idx_q:idx_q+8])[0]; idx_q += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack('<Q', edata[idx_q:idx_q+8])[0]; idx_q += 8
                    if local_hdr_offset == 0xFFFFFFFF:
                        local_hdr_offset = struct.unpack('<Q', edata[idx_q:idx_q+8])[0]; idx_q += 8
        
        base_fn = os.path.basename(fn)
        if base_fn in target_files:
            idx = target_files[base_fn]
            found_entries[idx] = {
                "idx": idx,
                "file": base_fn,
                "offset": local_hdr_offset,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "method": method,
            }
    
    assert len(found_entries) == len(target_files), f"Only found {len(found_entries)} / {len(target_files)}"
    return found_entries

def process_single_image(entry):
    idx = entry["idx"]
    dest = THUMBS_DIR / f"{idx}.jpg"
    if dest.exists() and dest.stat().st_size > 1000:
        return idx, True, "cached"

    # Fetch local header + compressed payload
    # Local header is 30 bytes + variable fn + extra
    hdr_bytes = fetch_range(HF_ZIP_URL, entry["offset"], entry["offset"] + 29)
    (sig, ver, flags, method, mod_t, mod_d, crc, comp_s, uncomp_s, fn_l, ex_l) = struct.unpack('<IHHHHHIIIHH', hdr_bytes)
    data_start = entry["offset"] + 30 + fn_l + ex_l
    data_end = data_start + entry["comp_size"] - 1

    comp_bytes = fetch_range(HF_ZIP_URL, data_start, data_end)
    if entry["method"] == 8: # Deflate
        raw_bytes = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    elif entry["method"] == 0: # Stored
        raw_bytes = comp_bytes
    else:
        raise ValueError(f"Unsupported compression method: {entry['method']}")

    img = Image.open(BytesIO(raw_bytes)).convert("RGB")
    thumb = img.resize((256, 256), Image.Resampling.BILINEAR)
    thumb.save(dest, format="JPEG", quality=85)
    return idx, True, "downloaded"

def main():
    entries = get_target_entries()
    print(f"Extracted CD metadata for all {len(entries)} test images.")
    
    missing = [e for idx, e in entries.items() if not (THUMBS_DIR / f"{idx}.jpg").exists() or (THUMBS_DIR / f"{idx}.jpg").stat().st_size < 1000]
    print(f"Thumbnails to download & generate: {len(missing)}")

    success_count = 0
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(process_single_image, e): e["idx"] for e in entries.values()}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                i, ok, status = fut.result()
                if ok:
                    success_count += 1
                if success_count % 100 == 0:
                    print(f"  Processed {success_count} / {len(entries)} thumbnails...")
            except Exception as e:
                print(f"  [Error] Failed index {idx}: {e}")

    print(f"\nFinal count of valid thumbnails in {THUMBS_DIR}: {len(list(THUMBS_DIR.glob('*.jpg')))} / 1000")

if __name__ == "__main__":
    main()
