import polars as pl

def read_parquet(file_path: str) -> pl.DataFrame:
    return pl.read_parquet(file_path)

df = read_parquet("results/ranked_candidates_jtvae_test.parquet")
df.write_csv("results/ranked_candidates_jtvae_test.csv")
