def add_volume(df):
    df = df.copy()

    df["Volume"] = (
        df["Length3"]
        * df["Height"]
        * df["Width"]
    )

    return df