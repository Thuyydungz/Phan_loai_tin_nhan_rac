from pathlib import Path
import pandas as pd

def load_local_csvs(data_dir: str = "data", train_name: str = "train.csv", test_name: str = "test.csv"):
    p = Path(data_dir)
    tr, te = p / train_name, p / test_name
    if not tr.exists():
        raise FileNotFoundError(f"Không thấy {tr}. Hãy đặt train.csv vào thư mục data/")
    df_train = pd.read_csv(tr)
    df_test = pd.read_csv(te) if te.exists() else None
    return df_train, df_test