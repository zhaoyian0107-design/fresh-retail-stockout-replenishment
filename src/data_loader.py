"""DuckDB-accelerated panel loader for FreshRetailNet-LT."""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd


def load_pilot_panel(
    train_path,
    eval_path,
    cities=(11, 4),
    val_start="2025-06-16",
):
    """Load train and eval parquet slices for selected cities, sorted by (store_id, product_id, dt).

    Returns a DataFrame with a 'split' column in {'train', 'val', 'test'}.
    """
    train_p = str(Path(train_path)).replace("\\", "/")
    eval_p = str(Path(eval_path)).replace("\\", "/")
    city_list = ", ".join(str(int(c)) for c in cities)

    con = duckdb.connect()
    df = con.sql(f"""
        SELECT *, 'train_raw' AS src FROM '{train_p}' WHERE city_id IN ({city_list})
        UNION ALL
        SELECT *, 'test'      AS src FROM '{eval_p}'  WHERE city_id IN ({city_list})
    """).df()
    con.close()

    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    df["split"] = np.where(
        df["src"] == "test",
        "test",
        np.where(df["dt"] >= pd.Timestamp(val_start), "val", "train"),
    )
    return df
