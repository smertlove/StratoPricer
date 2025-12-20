from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path


RANDOM_SEED = 42


def get_train_test_valid(df: pd.DataFrame):

    train, test = train_test_split(df, test_size=0.15, shuffle=True, random_state=RANDOM_SEED)
    train, valid = train_test_split(train, test_size=0.177, shuffle=True, random_state=RANDOM_SEED)

    targets = ["price", "price_class"]

    y_train = train[targets]
    X_train = train.drop(targets, axis=1)

    y_valid = valid[targets]
    X_valid = valid.drop(targets, axis=1)

    y_test = test[targets]
    X_test = test.drop(targets, axis=1)

    return X_train, y_train, X_valid, y_valid, X_test, y_test


def load_and_split(p: Path):
    df = pd.read_csv(p, sep="\t", index_col=0)
    return get_train_test_valid(df)
