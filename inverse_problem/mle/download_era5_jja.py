#!/usr/bin/env python3
"""
Download ERA5 monthly-mean 2 m temperature (t2m) over the eastern-Massachusetts
box, for the summer-average / years-as-replicates inverse problem.

Data model (David's suggestion)
-------------------------------
Instead of using 6-hourly snapshots (strongly autocorrelated in time) as the
statistical replicates, we form ONE field per year by averaging the summer
months (JJA = Jun/Jul/Aug). The replicates are then the individual years, which
are nearly independent. With 1994-2023 this gives n_r = 30 replicates.

We use the ERA5 *monthly-averaged reanalysis* product, so each (year, month)
is a single field: 30 years x 3 months = 90 fields, well within the CDS request
limits and far cheaper than the hourly product.

Requirements
------------
    pip install cdsapi xarray netCDF4
    A CDS personal access token in ~/.cdsapirc:
        url: https://cds.climate.copernicus.eu/api
        key: <your-personal-access-token>
    (Accept the "ERA5 monthly averaged data on single levels" licence on the
     Copernicus CDS website before the first download.)

Usage
-----
    python3 download_era5_jja.py                       # 1994-2023, JJA
    python3 download_era5_jja.py --years 2004 ... 2023
    python3 download_era5_jja.py --out era5_ma_jja_monthly.nc
"""

import argparse
import sys

# Download box must COVER the fixed MA mesh exterior box
#   (lon in [-72.15, -69.29], lat in [40.85, 43.54]; see generate_ma_mesh.py).
# ERA5 "area" is [North, West, South, East]; small margins added.
MA_AREA = [43.75, -72.20, 40.60, -68.50]


def build_request(years, months, variable="2m_temperature"):
    return {
        "product_type": "monthly_averaged_reanalysis",
        "variable": variable,
        "year": [str(y) for y in years],
        "month": [f"{m:02d}" for m in months],
        "time": "00:00",           # monthly means are stored at 00:00
        "area": MA_AREA,           # N, W, S, E
        "grid": [0.25, 0.25],      # native ERA5 resolution
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+",
                   default=list(range(1994, 2024)),
                   help="Years to download (default: 1994-2023 = 30 years).")
    p.add_argument("--months", type=int, nargs="+", default=[6, 7, 8],
                   help="Summer months (default: 6 7 8 = JJA).")
    p.add_argument("--variable", type=str, default="2m_temperature",
                   help="ERA5 single-level variable (default 2m_temperature; "
                        "e.g. skin_temperature).")
    p.add_argument("--out", type=str, default="era5_ma_jja_monthly.nc",
                   help="Output NetCDF file.")
    args = p.parse_args()

    try:
        import cdsapi
    except ImportError:
        sys.exit("ERROR: cdsapi not installed. Run: pip install cdsapi")

    request = build_request(args.years, args.months, args.variable)

    print("Submitting ERA5 monthly-means request:")
    print(f"  dataset  : reanalysis-era5-single-levels-monthly-means")
    print(f"  variable : {args.variable} (monthly_averaged_reanalysis)")
    print(f"  years    : {args.years[0]}-{args.years[-1]} ({len(args.years)} yrs)")
    print(f"  months   : {args.months} (summer average)")
    print(f"  area     : N={MA_AREA[0]} W={MA_AREA[1]} "
          f"S={MA_AREA[2]} E={MA_AREA[3]}")
    print(f"  output   : {args.out}")

    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-single-levels-monthly-means",
                    request, args.out)
    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
