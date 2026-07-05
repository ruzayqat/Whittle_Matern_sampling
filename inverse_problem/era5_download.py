#!/usr/bin/env python3
"""
Download ERA5 reanalysis 2 m temperature (t2m) over the eastern-Massachusetts
box used by the MA mesh, for use as data in the variable-order inverse problem.

The model field (solution of the variable-order SPDE) is mean-zero Gaussian, so
the raw temperature is later de-trended per location (era5_preprocess.py) and the
time snapshots are treated as approximately independent replicates for the MLE.

Requirements
------------
    pip install cdsapi
    A CDS personal access token in ~/.cdsapirc, e.g.:
        url: https://cds.climate.copernicus.eu/api
        key: <your-personal-access-token>
    Set up steps:
      1. Register / log in at https://cds.climate.copernicus.eu
      2. Accept the "ERA5 hourly data on single levels" licence (Datasets ->
         the dataset page -> "Download data" tab -> accept terms).
      3. Copy your Personal Access Token from your CDS profile page and put it,
         with the url above, into ~/.cdsapirc.

Usage
-----
    python3 era5_download.py                         # default: 2023, 4x/day
    python3 era5_download.py --years 2018 2019 2020  # several years
    python3 era5_download.py --out era5_ma_t2m.nc

The geographic box is taken from the MA exterior mesh bounding box
(lon in [-72.15, -69.29], lat in [40.85, 43.54]); see generate_ma_mesh.py.
"""

import argparse
import sys

# Download box must COVER the fixed MA mesh exterior box
#   (lon in [-72.15, -69.29], lat in [40.85, 43.54]; see generate_ma_mesh.py).
# We add a little margin to the north and south and extend east over the
# Atlantic (ocean side); the extra east water is not sampled by mesh DoFs,
# but keeps the box honest and avoids any edge extrapolation.
# ERA5 "area" is [North, West, South, East].
MA_AREA = [43.75, -72.20, 40.60, -68.50]


def build_request(years, months, days, times):
    return {
        "product_type": "reanalysis",
        "variable": "2m_temperature",
        "year": [str(y) for y in years],
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in days],
        "time": times,
        "area": MA_AREA,          # N, W, S, E
        "grid": [0.25, 0.25],     # native ERA5 resolution
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", default=[2023],
                   help="Years to download (default: 2023).")
    p.add_argument("--months", type=int, nargs="+",
                   default=list(range(1, 13)),
                   help="Months 1-12 (default: all).")
    p.add_argument("--days", type=int, nargs="+",
                   default=list(range(1, 32)),
                   help="Days 1-31 (default: all).")
    p.add_argument("--times", type=str, nargs="+",
                   default=["03:00", "06:00", "09:00",
                            "12:00", "15:00", "18:00"],
                   help="UTC times per day (default: 6x/day, every 3 h).")
    p.add_argument("--out", type=str, default="era5_ma_t2m.nc",
                   help="Output NetCDF file (default: era5_ma_t2m.nc).")
    args = p.parse_args()

    try:
        import cdsapi
    except ImportError:
        sys.exit("ERROR: cdsapi not installed. Run: pip install cdsapi")

    request = build_request(args.years, args.months, args.days, args.times)

    print("Submitting ERA5 request:")
    print(f"  variable : 2m_temperature")
    print(f"  years    : {args.years}")
    print(f"  area     : N={MA_AREA[0]} W={MA_AREA[1]} S={MA_AREA[2]} E={MA_AREA[3]}")
    print(f"  times    : {args.times}")
    print(f"  output   : {args.out}")

    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-single-levels", request, args.out)
    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
