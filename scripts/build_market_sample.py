from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

REVISION = "8fb23983607c36b8c617d872e79336243f307a9d"
URL = f"https://huggingface.co/datasets/glpltm/qlib_csi300/resolve/{REVISION}/daily_pv_debug.h5"
UPSTREAM_SHA256 = "03816baa04a9ccefeaca8ccd6968c30f6a9a879330ae496d6fa19d6cd3208ebc"
OUTPUT_SHA256 = "78e78e3a72c4b2fb279ba7ff3f82c1a7f6bed22e76453be13111071070c22c16"
OUTPUT = Path("data/sample/qlib_csi300_2018_2019.csv")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_text_sha256(path: Path) -> str:
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "daily_pv_debug.h5"
        urllib.request.urlretrieve(URL, source)  # noqa: S310 - pinned URL + checksum
        if sha256(source) != UPSTREAM_SHA256:
            raise RuntimeError("upstream checksum mismatch")
        frame = pd.read_hdf(source, key="data").reset_index()
        frame.columns = [str(column).removeprefix("$") for column in frame.columns]
        counts = frame.groupby("instrument").size()
        fields = ["open", "high", "low", "close", "volume"]
        complete = frame.groupby("instrument")[fields].apply(
            lambda values: values.notna().all().all()
        )
        assets = [
            asset
            for asset in counts[(counts == counts.max()) & complete].index
            if asset.startswith(("SH6", "SZ0", "SZ3"))
        ][:15]
        sample = frame[frame["instrument"].isin(assets)].rename(
            columns={"datetime": "date", "instrument": "asset"}
        )
        sample = sample[["date", "asset", "open", "high", "low", "close", "volume"]]
        sample = sample.sort_values(["date", "asset"])
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(OUTPUT, index=False, float_format="%.8f")
    if canonical_text_sha256(OUTPUT) != OUTPUT_SHA256:
        raise RuntimeError("derived sample checksum mismatch")
    print(f"wrote {OUTPUT} ({len(sample)} rows, {len(assets)} assets)")


if __name__ == "__main__":
    main()
