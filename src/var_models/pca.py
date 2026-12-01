"""PCA-based risk-factor bucketing.

With many risk factors a full copula gets expensive and noisy. The original project
reduced 55 risk factors to 41 by putting factors that behave almost identically into
one bucket (for example two closely related stocks, or neighbouring points of one
yield curve) and simulating only one representative per bucket.

Here each factor is placed in the plane of the first two principal components of the
standardised changes (its loadings). Factors whose loading points lie closer than
``max_distance`` are grouped. PCA is a suggestion: the original project also used
economic judgement (e.g. it refused to bucket two stocks with no logical link).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pca_loadings(changes: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """Loadings of each factor on the first principal components of standardised changes."""
    x = (changes - changes.mean()) / changes.std(ddof=1)
    _, s, vt = np.linalg.svd(x.to_numpy(), full_matrices=False)
    scale = s[:n_components] / np.sqrt(len(x) - 1)
    loadings = vt[:n_components].T * scale
    return pd.DataFrame(loadings, index=changes.columns,
                        columns=[f"PC{i + 1}" for i in range(n_components)])


def pca_buckets(changes: pd.DataFrame, max_distance: float = 0.15,
                n_components: int = 2) -> list[list[str]]:
    """Group factors whose PCA loading points are within ``max_distance`` of each other."""
    load = pca_loadings(changes, n_components)
    buckets: list[list[str]] = []
    for name, point in load.iterrows():
        for bucket in buckets:
            if np.linalg.norm(load.loc[bucket[0]] - point) < max_distance:
                bucket.append(name)
                break
        else:
            buckets.append([name])
    return buckets
