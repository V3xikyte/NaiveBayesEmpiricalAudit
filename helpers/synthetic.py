
from sklearn.datasets import (
    make_circles,
    make_classification,
    make_gaussian_quantiles,
    make_low_rank_matrix,
    make_moons,
    make_spd_matrix,
)

datasets = {
    "circles": make_circles(n_samples = 100, noise = 0.1, random_state = 42)[0],
    "classification": make_classification(
        n_samples = 100, n_features = 10, n_redundant = 4, random_state = 42
    )[0],
    "gaussian_quantiles": make_gaussian_quantiles(n_samples = 100, random_state = 42)[0],
    "low_rank_matrix": make_low_rank_matrix(n_samples = 100, n_features = 10, random_state = 42),
    "moons": make_moons(n_samples = 100, noise = 0.1, random_state = 42)[0],
    "spd_matrix": make_spd_matrix(n_dim = 10, random_state = 42),
}

for name, data in datasets.items():
    print(f"{name}: {data.shape}")
    