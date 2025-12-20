# I dislike gridsearch from sklearn bc it does not have a progress bar and it also hangs when tuning boostings.
# Thats why I always use my custom one.


from itertools import product
from tqdm import tqdm


def custom_gridsearch(
    model,
    param_grid,
    X_train,
    y_train,
    X_test,
    y_test,
    metric,
    greater_is_better=True,
):

    keys = param_grid.keys()
    value_combinations = product(*param_grid.values())

    best_metric = (float("inf"), -float('inf'))[greater_is_better]
    best_params = None

    for combination in tqdm(list(value_combinations)):
        params = {
            k: val
            for k, val
            in zip(keys, combination)
        }

        try:
            cur_model = model(**params)
            cur_model.fit(X_train, y_train)
        except Exception:
            continue
        preds= cur_model.predict(X_test)

        cur_metric = metric(y_test, preds)

        if greater_is_better:
            condition = cur_metric > best_metric
        else:
            condition = cur_metric < best_metric

        if condition:
            best_metric = cur_metric
            best_params = params

    return best_params, best_metric
