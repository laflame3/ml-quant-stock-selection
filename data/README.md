# Market sample data card

## Included artifact

`sample/qlib_csi300_2018_2019.csv` is a 15-instrument, 2018–2019 educational
slice derived deterministically from `daily_pv_debug.h5` in the
[`glpltm/qlib_csi300`](https://huggingface.co/datasets/glpltm/qlib_csi300)
dataset repository at revision `8fb23983607c36b8c617d872e79336243f307a9d`.

- Upstream file SHA-256: `03816baa04a9ccefeaca8ccd6968c30f6a9a879330ae496d6fa19d6cd3208ebc`
- Derived CSV SHA-256: `fa00e05f6d3180ada83b189d7958e0341fd7de9b59fcc76f36c2a2d7146e8e50`
- Upstream dataset card license: Apache-2.0
- Rows/assets: 7,305 / 15
- Date range: 2018-01-02 through 2019-12-31
- Fields: `date, asset, open, high, low, close, volume`

The deterministic selection retains the first 15 equity-like instruments with
the maximum date count and no missing OHLCV observation. Missing values are not
imputed or silently dropped.

The upstream card describes adjusted daily price/volume data but does not
document exchange-level corporate-action, suspension, price-limit, or
point-in-time index-membership semantics. Consequently this sample supports a
reproducible educational experiment, not a production backtest or investment
claim. The repository's MIT license covers code; this data retains its upstream
license and attribution.

Run `uv run --extra data python scripts/build_market_sample.py` to recreate the
CSV. The script pins both the upstream revision and checksum and fails closed on
any mismatch.
