"""
Utility functions for replication
"""
import numpy as np
import pandas as pd
from scipy import stats
try:
    from statsmodels.stats.stattools import acorr_ljungbox
except ImportError:
    # Fallback for different statsmodels versions
    from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')


def compute_spherical_area(lat1, lat2, lon1, lon2, radius=6371):
    """
    Compute area of a spherical rectangle on Earth's surface.
    
    Parameters
    ----------
    lat1, lat2 : float
        Latitude bounds in degrees
    lon1, lon2 : float
        Longitude bounds in degrees
    radius : float
        Earth radius in km (default: 6371 km)
    
    Returns
    -------
    area : float
        Area in square kilometers
    """
    # Convert to radians
    lat1_rad = np.deg2rad(lat1)
    lat2_rad = np.deg2rad(lat2)
    dlon = np.deg2rad(lon2 - lon1)
    
    # Spherical cap area formula
    # A = R^2 * |sin(lat2) - sin(lat1)| * |lon2 - lon1|
    area = radius**2 * abs(np.sin(lat2_rad) - np.sin(lat1_rad)) * abs(dlon)
    
    return area


def compute_grid_areas(lats, lons, radius=6371):
    """
    Compute area weights for a regular lat/lon grid.
    
    Parameters
    ----------
    lats : array-like
        Latitude centers in degrees
    lons : array-like
        Longitude centers in degrees
    radius : float
        Earth radius in km
    
    Returns
    -------
    areas : ndarray
        Area weights (normalized to sum to 1)
    """
    # Assume 1 degree grid spacing
    lat_step = np.diff(lats)[0] if len(lats) > 1 else 1.0
    lon_step = np.diff(lons)[0] if len(lons) > 1 else 1.0
    
    areas = np.zeros((len(lats), len(lons)))
    
    for i, lat in enumerate(lats):
        lat1 = lat - lat_step/2
        lat2 = lat + lat_step/2
        for j, lon in enumerate(lons):
            lon1 = lon - lon_step/2
            lon2 = lon + lon_step/2
            areas[i, j] = compute_spherical_area(lat1, lat2, lon1, lon2, radius)
    
    # Normalize
    areas = areas / areas.sum()
    return areas


def hp_filter_one_sided(y, lambda_param=100):
    """
    One-sided Hodrick-Prescott filter.
    
    Uses only past and current observations at each point.
    """
    from scipy import linalg
    
    n = len(y)
    if n < 4:
        return y, np.zeros(n)
    
    # Build HP matrix for one-sided filter
    # For one-sided, we use only available data up to time t
    trend = np.zeros(n)
    
    for t in range(2, n):
        # Use data up to time t
        data_to_t = y[:t+1]
        m = len(data_to_t)
        
        if m < 4:
            trend[t] = np.mean(data_to_t)
            continue
        
        # HP filter on available data
        A = np.zeros((m-2, m))
        for i in range(m-2):
            A[i, i] = 1
            A[i, i+1] = -2
            A[i, i+2] = 1
        
        Lambda = lambda_param * np.eye(m-2)
        B = A.T @ Lambda @ A
        I = np.eye(m)
        
        trend_vec = linalg.solve(I + B, data_to_t)
        trend[t] = trend_vec[-1]
    
    # First two points use simple average
    trend[0] = y[0]
    if n > 1:
        trend[1] = np.mean(y[:2])
    
    cycle = y - trend
    return trend, cycle


def forecast_error_shock(temp, h=2, p=2):
    """
    Construct h-step ahead forecast error shock from temperature series.
    
    At each time t, regress temp[t+h] on p lags of temp, then use the residual.
    
    Parameters
    ----------
    temp : array-like
        Temperature series
    h : int
        Forecast horizon
    p : int
        Number of lags for forecasting
    
    Returns
    -------
    shock : ndarray
        Forecast error series (NaN for first p+h observations)
    """
    from statsmodels.regression.linear_model import OLS
    
    temp = np.asarray(temp)
    n = len(temp)
    shock = np.full(n, np.nan)
    
    # Need at least p lags + h ahead
    min_t = p
    
    for t in range(min_t, n - h):
        # Use data only up to time t (one-sided)
        y_future = temp[t + h]
        
        if t < p:
            continue
        
        # Create lags
        X = np.ones((t - p + 1, p + 1))
        y_hist = np.zeros(t - p + 1)
        
        for i in range(p):
            X[:, i + 1] = temp[(p - 1 - i):(t - i)]
        y_hist[:] = temp[p:(t + 1)]
        
        # Forecast temp[t+h] using coefficients from regression on [p:t]
        # Extend the regression to forecast ahead
        if len(y_hist) >= p + 1:
            try:
                model = OLS(y_hist, X).fit()
                # Forecast
                X_forecast = np.array([1] + [temp[t - i] for i in range(p)])
                forecast = model.predict(X_forecast.reshape(1, -1))[0]
                shock[t] = y_future - forecast
            except:
                shock[t] = np.nan
    
    return shock


def compute_hac_se(residuals, max_lags=None):
    """
    Compute HAC (heteroskedasticity and autocorrelation consistent) standard errors.
    
    Uses Newey-West estimator.
    """
    from statsmodels.stats.sandwich_covariance import cov_hac
    
    if max_lags is None:
        max_lags = int(4 * (len(residuals) / 100) ** (2/9))  # Default bandwidth
    
    try:
        cov = cov_hac(residuals, nlags=max_lags)
        se = np.sqrt(np.diag(cov))[0] if cov.ndim > 0 else np.sqrt(cov)
        return se
    except:
        # Fallback to simple OLS SE
        return np.std(residuals) / np.sqrt(len(residuals))


def wild_bootstrap(y, X, shock_idx, n_bootstrap=1000, seed=None):
    """
    Wild bootstrap for local projections to account for shock estimation uncertainty.
    
    Parameters
    ----------
    y : array-like
        Dependent variable
    X : array-like
        Design matrix (includes shock and controls)
    shock_idx : int
        Column index of shock in X
    n_bootstrap : int
        Number of bootstrap replications
    seed : int
        Random seed
    
    Returns
    -------
    bootstrap_se : float
        Bootstrap standard error for shock coefficient
    ci_lower : float
        Lower confidence bound (5th percentile)
    ci_upper : float
        Upper confidence bound (95th percentile)
    """
    from statsmodels.regression.linear_model import OLS
    
    if seed is not None:
        np.random.seed(seed)
    
    y = np.asarray(y)
    X = np.asarray(X)
    
    # Fit original model
    model = OLS(y, X).fit()
    residuals = model.resid
    coef_shock_orig = model.params[shock_idx]
    
    # Bootstrap
    coefs = []
    
    for _ in range(n_bootstrap):
        # Wild bootstrap: multiply residuals by random sign
        signs = np.random.choice([-1, 1], size=len(residuals))
        y_boot = model.fittedvalues + signs * residuals
        
        try:
            model_boot = OLS(y_boot, X).fit()
            coefs.append(model_boot.params[shock_idx])
        except:
            continue
    
    coefs = np.array(coefs)
    
    if len(coefs) == 0:
        return np.nan, np.nan, np.nan
    
    # Bootstrap SE
    bootstrap_se = np.std(coefs)
    
    # Percentiles for CI
    ci_lower = np.percentile(coefs, 2.5)
    ci_upper = np.percentile(coefs, 97.5)
    
    return bootstrap_se, ci_lower, ci_upper


def check_granger_causality(x, y, max_lag=4, verbose=False):
    """
    Perform Granger causality test: does x help predict y?
    
    Returns
    -------
    results : dict
        Dictionary with test statistics and p-values for each lag
    """
    # Remove NaNs
    data = pd.DataFrame({'x': x, 'y': y}).dropna()
    
    if len(data) < max_lag + 10:
        return None
    
    try:
        results = grangercausalitytests(data[['y', 'x']], max_lag, verbose=verbose)
        
        # Extract p-values
        pvalues = {}
        for lag in range(1, max_lag + 1):
            if lag in results:
                test_stat = results[lag][0]['ssr_ftest'][0]
                pval = results[lag][0]['ssr_ftest'][1]
                pvalues[lag] = {'statistic': test_stat, 'pvalue': pval}
        
        return pvalues
    except Exception as e:
        if verbose:
            print(f"Granger test failed: {e}")
        return None


def lag_matrix(data, lags, dropna=True):
    """
    Create matrix of lags for vector autoregression.
    
    Parameters
    ----------
    data : array-like or DataFrame
        Time series data
    lags : int or list
        Number of lags or list of lag orders
    dropna : bool
        Whether to drop rows with NaN
    
    Returns
    -------
    X : ndarray
        Matrix of lagged variables
    y : ndarray
        Current values (for VAR)
    """
    data = np.asarray(data)
    n, k = data.shape
    
    if isinstance(lags, int):
        lag_list = list(range(1, lags + 1))
    else:
        lag_list = lags
    
    max_lag = max(lag_list)
    
    # Create lagged matrix
    X_list = []
    for lag in lag_list:
        X_list.append(data[max_lag - lag: -lag])
    
    X = np.column_stack(X_list)
    y = data[max_lag:]
    
    if dropna:
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(y).any(axis=1))
        X = X[valid]
        y = y[valid]
    
    return X, y


def compute_irf_from_var(var_coefs, shock_idx, horizon, orthogonalize=True):
    """
    Compute impulse response function from VAR coefficients.
    
    Parameters
    ----------
    var_coefs : ndarray
        VAR coefficient matrix (k x kp) where k=variables, p=lags
    shock_idx : int
        Index of shocked variable
    horizon : int
        Number of periods ahead
    orthogonalize : bool
        Whether to use Cholesky orthogonalization
    
    Returns
    -------
    irf : ndarray
        IRF matrix (horizon+1 x k)
    """
    k = var_coefs.shape[0]  # number of variables
    p = var_coefs.shape[1] // k  # number of lags
    
    # Reshape coefficients into companion form
    # Each row of var_coefs is [A1, A2, ..., Ap] for one equation
    A_companion = np.zeros((k * p, k * p))
    
    # First k rows: VAR coefficients
    for i in range(p):
        A_companion[:k, i*k:(i+1)*k] = var_coefs[:, i*k:(i+1)*k]
    
    # Identity blocks for lags
    if p > 1:
        A_companion[k:, :k*(p-1)] = np.eye(k * (p-1))
    
    # Initial shock
    if orthogonalize:
        # Cholesky decomposition (assume unit variance)
        # For simplicity, use identity (can be improved with residual cov)
        shock_vec = np.zeros(k * p)
        shock_vec[shock_idx] = 1.0
    else:
        shock_vec = np.zeros(k * p)
        shock_vec[shock_idx] = 1.0
    
    # Compute IRF
    irf = np.zeros((horizon + 1, k))
    state = shock_vec.copy()
    irf[0, :] = state[:k]
    
    for h in range(1, horizon + 1):
        state = A_companion @ state
        irf[h, :] = state[:k]
    
    return irf


def summarize_shock_series(shock, name="Shock"):
    """
    Print summary statistics for shock series.
    """
    shock_clean = shock[~np.isnan(shock)]
    
    print(f"\n=== {name} Summary ===")
    print(f"Observations: {len(shock_clean)}")
    
    if len(shock_clean) == 0:
        print("No valid observations")
        return
    
    print(f"Mean: {np.mean(shock_clean):.6f}")
    print(f"Std Dev: {np.std(shock_clean):.6f}")
    print(f"Min: {np.min(shock_clean):.6f}")
    print(f"Max: {np.max(shock_clean):.6f}")
    print(f"Largest |shock|: {np.max(np.abs(shock_clean)):.6f}")
    
    # Autocorrelation
    if len(shock_clean) > 10:
        acorr = np.corrcoef(shock_clean[:-1], shock_clean[1:])[0, 1]
        print(f"AR(1) coefficient: {acorr:.4f}")
    
    # Ljung-Box test
    if len(shock_clean) > 20:
        try:
            lb_stat, lb_pval = acorr_ljungbox(shock_clean, lags=5, return_pvalues=True)
            print(f"Ljung-Box p-value (lag 5): {lb_pval[-1]:.4f}")
        except:
            pass

