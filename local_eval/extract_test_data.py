"""Trich xuat rieng 5 tap test tu out/polyp_difom_ready.bin trong dataset.zip.

Khong giai nen toan bo .bin (5.85 GB) ra dia: mo tar stream truc tiep tu zip,
chi ghi cac member test_*/(images|masks) vao datasets/test/<TenChuan>/.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = ROOT / "datasets" / "raw" / "dataset.zip"
DEFAULT_OUT = ROOT / "datasets" / "test"

BIN_PATH = "out/polyp_difom_ready.bin"
SHA_PATH = "out/polyp_difom_ready.sha256"

# ten thu muc trong tar -> ten tap test chuan hoa
TEST_DIR_MAP = {
    "test_cvc300": "CVC-300",
    "test_cvc": "CVC-ClinicDB",
    "test_colondb": "CVC-ColonDB",
    "test_etis": "ETIS-LaribPolypDB",
    "test_kvasir": "Kvasir",
}
EXPECTED_COUNTS = {
    "CVC-300": 60,
    "CVC-ClinicDB": 62,
    "CVC-ColonDB": 380,
    "ETIS-LaribPolypDB": 196,
    "Kvasir": 100,
}


class HashingReader:
    """Boc stream de vua doc tar vua tinh sha256 cua .bin."""

    def __init__(self, stream):
        self._stream = stream
        self._hash = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        if data:
            self._hash.update(data)
            self.bytes_read += len(data)
        return data

    def drain(self) -> None:
        while True:
            data = self._stream.read(1 << 20)
            if not data:
                break
            self._hash.update(data)
            self.bytes_read += len(data)

    def hexdigest(self) -> str:
        return self._hash.hexdigest()


def extract(zip_path: Path, out_root: Path, verify_sha: bool = True) -> None:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Khong thay {zip_path}")
    out_root.mkdir(parents=True, exist_ok=True)

    counts = {name: {"images": 0, "masks": 0} for name in TEST_DIR_MAP.values()}
    skipped = 0
    expected_sha = None

    with zipfile.ZipFile(zip_path) as zf:
        if verify_sha and SHA_PATH in zf.namelist():
            expected_sha = zf.read(SHA_PATH).decode("utf-8").split()[0].strip()
        with zf.open(BIN_PATH) as raw:
            reader = HashingReader(raw)
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    parts = [p for p in PurePosixPath(member.name).parts if p not in ("", ".")]
                    # Dang: polyp_difom_ready / test_xxx / images|masks / file
                    if len(parts) == 4 and parts[1] in TEST_DIR_MAP and parts[2] in ("images", "masks"):
                        ds_name = TEST_DIR_MAP[parts[1]]
                        sub = parts[2]
                        filename = parts[3]
                        dest = out_root / ds_name / sub / filename
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        src = tar.extractfile(member)
                        if src is None:
                            raise RuntimeError(f"Khong doc duoc member {member.name}")
                        with src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst, length=1 << 20)
                        counts[ds_name][sub] += 1
                    else:
                        skipped += 1
            reader.drain()

    actual_sha = reader.hexdigest()
    print(f"Da doc {reader.bytes_read / 2**30:.2f} GiB tu {BIN_PATH}; bo qua {skipped} entry khong phai test.")
    if expected_sha:
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA256 khong khop: {actual_sha} != {expected_sha}")
        print(f"SHA256 khop: {actual_sha}")
    elif verify_sha:
        print("Khong tim thay file .sha256 trong zip, bo qua kiem tra toan ven.")

    total_pairs = 0
    for ds_name, exp in EXPECTED_COUNTS.items():
        imgs, masks = counts[ds_name]["images"], counts[ds_name]["masks"]
        print(f"  {ds_name:<20} images={imgs:<4} masks={masks:<4}")
        if imgs != exp or masks != exp:
            raise RuntimeError(f"{ds_name}: can {exp} cap, thuc te images={imgs}, masks={masks}")
        total_pairs += imgs
    # Kiem tra moi anh co mask cung stem
    for ds_name in EXPECTED_COUNTS:
        img_stems = {p.stem for p in (out_root / ds_name / "images").iterdir() if p.is_file()}
        mask_stems = {p.stem for p in (out_root / ds_name / "masks").iterdir() if p.is_file()}
        missing = img_stems - mask_stems
        extra = mask_stems - img_stems
        if missing or extra:
            raise RuntimeError(f"{ds_name}: lech cap stem | thieu mask={len(missing)}, thua mask={len(extra)}")
    print(f"Hoan tat: {total_pairs} cap anh/mask tai {out_root}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-sha", action="store_true", help="Bo qua kiem tra SHA256")
    args = ap.parse_args()
    extract(args.zip, args.out, verify_sha=not args.no_sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
