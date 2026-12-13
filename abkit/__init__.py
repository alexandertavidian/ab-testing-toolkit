"""abkit: a small, tested toolkit for analyzing online A/B experiments."""
from .stats import (  # noqa: F401
    Effect, mean_test, proportion_test, ratio_test, naive_ratio_test, cuped_test,
    cuped_adjust, srm_check, benjamini_hochberg, sample_size_means,
    sample_size_proportion, power_means, bootstrap_ci,
)
from .sequential import always_valid_pvalues, always_valid_ci, msprt_lambda  # noqa: F401
from . import sequential  # noqa: F401,E402
