# Copyright 2026 AstroLab Software
# Author: Rupesh Durgesh
#
# Licensed under the MIT License;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://opensource.org/licenses/mit-license.php
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""
    is_rising prefilter approach from:
    Early Identification of Optical Tidal Disruption Events: A science module for the Fink broker
        https://arxiv.org/abs/2507.17499

    The functions below are adapted from:
    https://github.com/astrolabsoftware/fink-filters/blob/master/fink_filters/ztf/filter_early_tde_candidates/prefilter.py
    Modified to handle the inputs of this repo
"""

import numpy as np


INTERESTING_FILTERS = ["g", "r", "i", "z"]
NSIGMA_RISE = 2
NSIGMA_DECAY = 2
NSIGMA_SLOPE = 3


def get_slope(mjd: np.ndarray,
              flux:np.ndarray,
              fluxerr: np.ndarray):
    """Computes slope of a light curve

    Parameters
    ----------
    mjd: np.array
        observation time
    flux: np.array
        observed flux
    fluxerr: np.array or bool (optional)
        observed flux error. If False do not take errors into account
        when binning light curve. Default is False.


    Returns
    -------
    slope: float
        slope of the fit
    error: float
        standard error of the slope
    """
    x = np.atleast_1d(mjd)
    y = np.atleast_1d(flux)
    dy = np.atleast_1d(fluxerr)

    idx = np.isfinite(x) & np.isfinite(y) & np.isfinite(dy)

    if len(x[idx]) < 3 or np.ptp(x[idx]) == 0:
        return 0, 0

    p, cov = np.polyfit(
        x[idx] - np.mean(x[idx]), y[idx] - np.mean(y),
        1, w=1 / dy[idx], cov="unscaled"
    )
    dp = np.sqrt(np.diag(cov))

    return p[0], dp[0]


def is_rising(flux: np.ndarray,
              fluxerr: np.ndarray,
              mjd: np.ndarray,
              current_filter: str,
              use_slope: bool = True) -> bool:
    """Checks if the light curve is rising.

    Parameters
    ----------
    flux: np.array
        observed flux
    fluxerr: np.array or bool (optional)
        observed flux error. If False do not take errors into account
        when binning light curve. Default is False.
    mjd: np.array
        observation time
    current_filter: np.array
        filter
    use_slope: bool
        If slope of the light curve to be considered

    Returns
    -------
    is_rising: bool
        Returns true if the checks flag a light curve as rising
    """

    is_decay = False
    is_rise = False

    if current_filter not in INTERESTING_FILTERS:
        return False

    idx = flux == flux
    if np.sum(idx) < 2:
        return False

    diff = flux[idx][:-1] - flux[idx][-1]
    differr = np.hypot(fluxerr[idx][:-1], fluxerr[idx][-1])

    if np.any(diff > NSIGMA_DECAY * differr):
        is_decay = True

    # Last point is significantly higher than the min?..
    diff = flux[idx][-1] - flux[idx][:-1]
    if np.any(diff > NSIGMA_RISE * differr):
        is_rise = True

    if np.sum(idx) >= 3 and use_slope:
        # Slope is significantly positive?..
        slope, serr = get_slope(mjd[idx], flux[idx], fluxerr[idx])

        if slope > NSIGMA_SLOPE * serr:
            is_rise = True

    # Any point is significantly lower than the previous?..
    diff = flux[idx][:-1] - flux[idx][1:]
    differr = np.hypot(fluxerr[idx][:-1], fluxerr[idx][1:])

    if np.any(diff > NSIGMA_DECAY * differr):
        is_decay = True

    return is_rise and not is_decay
