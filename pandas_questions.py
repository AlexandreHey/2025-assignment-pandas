"""Plotting referendum results in pandas.

In short, we want to make beautiful map to report results of a referendum. In
some way, we would like to depict results with something similar to the maps
that you can find here:
https://github.com/x-datascience-datacamp/datacamp-assignment-pandas/blob/main/example_map.png

To do that, you will load the data as pandas.DataFrame, merge the info and
aggregate them by regions and finally plot them on a map using `geopandas`.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd


def _find_col(df, candidates):
    """Return the first matching column name from candidates."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"None of {candidates} found in columns: {list(df.columns)}"
    )


def _normalize_dep_code(series):
    """Normalize department codes (e.g. '1' -> '01', keep '2A', '2B')."""
    s = series.astype(str).str.strip()
    is_digits = s.str.fullmatch(r"\d+")
    s = s.where(~is_digits, s.str.zfill(2))
    return s


def load_data():
    """Load data from the CSV files referundum/regions/departments."""
    referendum = pd.read_csv("data/referendum.csv", sep=";")
    regions = pd.read_csv("data/regions.csv")
    departments = pd.read_csv("data/departments.csv")
    return referendum, regions, departments


def merge_regions_and_departments(regions, departments):
    """Merge regions and departments in one DataFrame.

    The columns in the final DataFrame should be:
    ['code_reg', 'name_reg', 'code_dep', 'name_dep']
    """
    reg_code = _find_col(
        regions, ["code_reg", "Code région", "code_region", "code"]
    )
    reg_name = _find_col(
        regions, ["name_reg", "Nom région", "name_region", "name"]
    )

    dep_code = _find_col(
        departments,
        ["code_dep", "Code département", "code_departement", "code"]
    )
    dep_name = _find_col(
        departments,
        [
            "name_dep", "Nom département", "name_departement", "name"
        ]
    )
    dep_reg_code = _find_col(
        departments,
        ["code_reg", "Code région", "code_region", "region_code", "code_reg"]
    )

    reg = regions[[reg_code, reg_name]].rename(
        columns={reg_code: "code_reg", reg_name: "name_reg"}
    )
    dep = departments[[dep_code, dep_name, dep_reg_code]].rename(
        columns={
            dep_code: "code_dep",
            dep_name: "name_dep",
            dep_reg_code: "code_reg",
        }
    )

    reg["code_reg"] = reg["code_reg"].astype(str)
    dep["code_reg"] = dep["code_reg"].astype(str)
    dep["code_dep"] = dep["code_dep"].astype(str)

    merged = dep.merge(reg, on="code_reg", how="inner")
    merged = merged[["code_reg", "name_reg", "code_dep", "name_dep"]]
    return merged


def merge_referendum_and_areas(referendum, regions_and_departments):
    """Merge referendum and regions_and_departments in one DataFrame.

    You can drop the lines relative to DOM-TOM-COM departments, and the
    french living abroad, which all have a code that contains `Z`.
    """
    ref = referendum.copy()
    areas = regions_and_departments.copy()
    dept_code_col = _find_col(ref, ["Department code"])
    ref[dept_code_col] = _normalize_dep_code(ref[dept_code_col])
    areas["code_dep"] = _normalize_dep_code(areas["code_dep"])

    mask_z = ref[dept_code_col].str.contains("Z", na=False)
    ref = ref.loc[~mask_z].copy()

    merged = ref.merge(
        areas[["code_dep", "code_reg", "name_reg", "name_dep"]],
        left_on=dept_code_col,
        right_on="code_dep",
        how="inner",
    )

    merged = merged.dropna()

    expected_cols = [
        "Department code",
        "Department name",
        "Town code",
        "Town name",
        "Registered",
        "Abstentions",
        "Null",
        "Choice A",
        "Choice B",
        "code_dep",
        "code_reg",
        "name_reg",
        "name_dep",
    ]
    return merged[expected_cols]


def compute_referendum_result_by_regions(referendum_and_areas):
    """Return a table with the absolute count for each region."""
    df = referendum_and_areas.copy()

    numeric_cols = [
        "Registered", "Abstentions", "Null", "Choice A", "Choice B"
        ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    grouped = (
        df.groupby(["code_reg", "name_reg"], as_index=False)[numeric_cols]
        .sum()
        .set_index("code_reg")
    )
    return grouped


def plot_referendum_map(referendum_result_by_regions):
    """Plot a map with the results from the referendum."""
    geo_paths = [Path("regions.geojson"), Path("data/regions.geojson")]
    geo_path = next((p for p in geo_paths if p.exists()), None)
    if geo_path is None:
        raise FileNotFoundError("regions.geojson not found.")

    gdf = gpd.read_file(geo_path)

    # Pick a join key that exists in the GeoJSON
    if "code_reg" in gdf.columns:
        join_key = "code_reg"
    elif "code" in gdf.columns:
        join_key = "code"
    elif "name_reg" in gdf.columns:
        join_key = "name_reg"
    elif "name" in gdf.columns:
        join_key = "name"
    else:
        raise KeyError(
            "GeoJSON must contain a region identifier column (code/name)."
        )

    res = referendum_result_by_regions.reset_index().copy()

    # If we join on codes, make sure codes are strings on both sides
    if join_key in ("code_reg", "code"):
        gdf[join_key] = gdf[join_key].astype(str)
        res["code_reg"] = res["code_reg"].astype(str)
        gdf_merged = gdf.merge(res, left_on=join_key, right_on="code_reg",
                               how="inner")
    else:
        gdf_merged = gdf.merge(res, left_on=join_key, right_on="name_reg",
                               how="inner")

    expressed = gdf_merged["Choice A"] + gdf_merged["Choice B"]
    gdf_merged["ratio"] = gdf_merged["Choice A"] / expressed

    gdf_merged.plot(column="ratio", legend=True)
    return gdf_merged


if __name__ == "__main__":
    referendum, df_reg, df_dep = load_data()
    regions_and_departments = merge_regions_and_departments(df_reg, df_dep)
    referendum_and_areas = merge_referendum_and_areas(
        referendum, regions_and_departments
    )
    referendum_results = compute_referendum_result_by_regions(
        referendum_and_areas
    )
    print(referendum_results)
    plot_referendum_map(referendum_results)
    plt.show()
