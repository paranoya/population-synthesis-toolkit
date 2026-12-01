import os
from glob import glob
from copy import deepcopy
import numpy as np

from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy import units as u
from astropy import units
from astropy import constants
from pst.utils import (check_unit, flux_conserving_interpolation, trapz,
                       convert_wavelength_medium)


def _alpha_fe_values(value):
    """Return [alpha/Fe] as a float array in dex.

    Bare numbers are interpreted as dex.
    """
    if isinstance(value, u.Quantity):
        if value.unit == u.dex or value.unit == u.dimensionless_unscaled:
            return np.asarray(value.value, dtype=float)
        raise u.UnitTypeError(
            f"[alpha/Fe] must be given in dex, got unit '{value.unit}'")
    return np.asarray(value, dtype=float)


def _axis_interpolation(grid, values, log=False):
    """Helper function for linear interpolation indices and weights along one SSP grid axis.

    Parameters
    ----------
    grid : np.ndarray
        Strictly increasing grid nodes.
    values : np.ndarray
        Values to interpolate. Values outside the grid are clipped to the edges.
    log : bool, optional
        If True, interpolate linearly in ``log(values)``.

    Returns
    -------
    upper_idx : np.ndarray of int
        Index of the upper node of each value. The lower node is
        ``upper_idx - 1``, except for single-node grids, where only node 0
        exists and receives all the weight.
    upper_weight : np.ndarray of float
        Weight of the upper node, in [0, 1].
    """
    values = np.asarray(values, dtype=float)
    if grid.size == 1:
        return (np.zeros(values.shape, dtype=int),
                np.ones(values.shape, dtype=float))
    upper_idx = np.clip(grid.searchsorted(values), 1, grid.size - 1)
    lower_idx = upper_idx - 1
    if log:
        upper_weight = np.log(values / grid[lower_idx])
        upper_weight /= np.log(grid[1:] / grid[:-1])[lower_idx]
    else:
        upper_weight = values - grid[lower_idx]
        upper_weight /= np.diff(grid)[lower_idx]
    return upper_idx, np.clip(upper_weight, 0., 1.)


def _axis_corners(upper_idx, upper_weight, n_nodes):
    """Stack the interpolation nodes of one axis.

    Returns arrays of shape ``(2, n)`` with the lower and upper node indices and
    their weights, or ``(1, n)`` for single-node axes (no lower node).
    """
    if n_nodes == 1:
        return upper_idx[np.newaxis], upper_weight[np.newaxis]
    return (np.stack((upper_idx - 1, upper_idx)),
            np.stack((1. - upper_weight, upper_weight)))


def _resample_spectra(target_wl, ref_wl, cube, chunk_size=2**24,
                      out_dtype=np.float32, **interp_kwargs):
    """Flux-conserving resampling of every spectrum in ``cube``.

    Parameters
    ----------
    target_wl, ref_wl : array-like or Quantity
        Output and input wavelength grids (see
        :func:`pst.utils.flux_conserving_interpolation`).
    cube : Quantity
        Spectra along the last axis, any leading shape.
    chunk_size : int, optional
        Maximum number of input values resampled per batch, to bound the
        temporary float64 memory (default 2**24, ~128 MB).
    out_dtype : dtype, optional
        Output dtype (default float32).
    **interp_kwargs
        Passed to :func:`pst.utils.flux_conserving_interpolation`.

    Returns
    -------
    new_cube : Quantity
        Shape ``cube.shape[:-1] + (target_wl.size,)``, same unit as ``cube``.

    Notes
    -----
    With ``method="binfrac"`` (default) the bin-overlap matrix depends only on
    the wavelength grids, so the spectra are resampled in batches (one sparse
    matrix product each) rather than one at a time. Other methods fall back to
    a loop over spectra.
    """
    n_wl = cube.shape[-1]
    flat = cube.value.reshape(-1, n_wl)
    n_new = np.size(target_wl)
    out = np.empty((flat.shape[0], n_new), dtype=out_dtype)
    if interp_kwargs.get("method", "binfrac") == "binfrac":
        step = max(1, int(chunk_size // n_wl))
        for start in range(0, flat.shape[0], step):
            block = flat[start:start + step]
            # Wavelength along the first axis, one column per spectrum
            out[start:start + step] = np.asarray(flux_conserving_interpolation(
                target_wl, ref_wl, block.T, **interp_kwargs)).T
    else:
        for i, spectrum in enumerate(flat):
            out[i] = np.asarray(flux_conserving_interpolation(
                target_wl, ref_wl, spectrum, **interp_kwargs))
    return out.reshape(*cube.shape[:-1], n_new) << cube.unit


def _project_on_grid(weights, cube):
    """Sum ``cube`` over its SSP axes weighted by ``weights``.

    ``weights`` has the SSP grid shape ``(n_alpha_fe, n_metallicities, n_ages)``
    and ``cube`` has that shape plus a trailing axis (e.g. wavelength). Cubes
    without the leading [alpha/Fe] axis are accepted when ``n_alpha_fe == 1``.
    """
    weights = weights.reshape(cube.shape[:-1])
    return np.tensordot(weights, cube, axes=weights.ndim)


class SSPBase(object):
    """Base class that represents a model of Simple Stellar Populations.
    
    Description
    -----------
    This class is meant for representing a model of Simple Stellar Populations
    that is mainly composed by a discreted grid of ages and metallicities and
    their associated spectral energy distributions.

    Attributes
    ----------
    ages: astropy.units.Quantity
        Ages of the SSPs.
    metallicities: astropy.units.Quantity
        Metallicities of the SSPs.
    L_lambda: astropy.units.Quantity
        Spectral energy distribution of each SSP. Each dimension correspond to
        (metallicity, ages, wavelength), or ([alpha/Fe], metallicity, ages,
        wavelength) for models with several [alpha/Fe] values.
    wavelength: astroy.units.Quantity
        Wavelength array associated to the SED of the SSPs.
    wavelength_medium: str
        Medium of ``wavelength``, "air" (default) or "vacuum". Models that are
        tabulated in the other medium are converted when they are loaded. Set
        it before initialising a model, e.g. ``SSPBase.wavelength_medium = "vacuum"``.
    """
    default_path = os.getenv("PST_SSP_DIR", os.path.join(os.path.dirname(__file__), "data", "ssp"))
    wavelength_medium = "air"

    @property
    def name(self):
        """Name of the SSP model."""
        if hasattr(self, '_name'):
            return self._name
        else:
            return None
    
    @name.setter
    def name(self, value):
        self._name = value

    @property
    def isochrone(self):
        """Isochrone model associated to the SSP model."""
        if hasattr(self, '_isochrone'):
            return self._isochrone
        else:
            return None
    
    @isochrone.setter
    def isochrone(self, value):
        self._isochrone = value
    
    @property
    def stellar_library(self):
        """Stellar atmospheres model associated to the SSP model."""
        if hasattr(self, '_stellar_library'):
            return self._stellar_library
        else:
            return None
    
    @stellar_library.setter
    def stellar_library(self, value):
        self._stellar_library = value

    @property
    def imf(self):
        """Return the IMF associated to the SSP model."""
        if hasattr(self, '_imf'):
            return self._imf
        else:
            return None
    
    @imf.setter
    def imf(self, value):
        """Set the IMF associated to the SSP model."""
        self._imf = value

    @property
    def ages(self):
        """Ages of the SSPs."""
        return self._ages

    @ages.setter
    def ages(self, ages_array):
        check_unit(ages_array, u.Gyr)
        self._ages = ages_array

    @property
    def metallicities(self):
        """Metallicities of the SSPs."""
        return self._metallicities

    @metallicities.setter
    def metallicities(self, metallicities_array):
        check_unit(metallicities_array, u.dimensionless_unscaled)
        self._metallicities = metallicities_array

    @property
    def alpha_fe(self):
        """[alpha/Fe] grid of the SSPs, in ``dex(1)``, or None for models
        that only provide a single (typically solar-scaled) abundance pattern."""
        return getattr(self, '_alpha_fe', None)

    @alpha_fe.setter
    def alpha_fe(self, value):
        """Set the [alpha/Fe] grid of the SSPs.

        Accepts bare numbers (interpreted as dex), ``u.dex`` or ``u.dex(1)``
        quantities, scalars or 1D arrays. Values must be strictly increasing.
        ``None`` removes the [alpha/Fe] axis.
        """
        if value is None:
            self._alpha_fe = None
            return
        values = np.atleast_1d(_alpha_fe_values(value))
        if values.ndim != 1:
            raise ValueError("alpha_fe must be a scalar or a 1D array")
        if not np.all(np.isfinite(values)):
            raise ValueError("alpha_fe values must be finite")
        if np.any(np.diff(values) <= 0):
            raise ValueError("alpha_fe values must be strictly increasing")
        self._alpha_fe = values << u.dex(u.dimensionless_unscaled)

    @property
    def available_models(self):
        """Boolean mask of the (alpha/Fe, metallicity) nodes that have a model.

        Shape ``(n_alpha_fe, n_metallicities)``, or None when the grid is
        complete. Some libraries (e.g. BPASS) do not provide every metallicity
        for every [alpha/Fe]. The SEDs of missing nodes are zero and
        :meth:`get_weights` never assigns mass to them. At each [alpha/Fe] the
        metallicity interpolation only uses the available nodes.
        """
        return getattr(self, '_available_models', None)

    @available_models.setter
    def available_models(self, value):
        """Set the mask of available models (None for a complete grid)."""
        if value is None:
            self._available_models = None
            self._available_z_idx = None
            return
        mask = np.asarray(value, dtype=bool)
        expected = (self.n_alpha_fe, self.n_metallicities)
        if mask.shape != expected:
            raise ValueError(
                f"available_models must have shape {expected}; got {mask.shape}")
        if not mask.any(axis=1).all():
            raise ValueError(
                "Every [alpha/Fe] value needs at least one available metallicity")
        if mask.all():
            self.available_models = None
            return
        self._available_models = mask
        # Available metallicity indices of each [alpha/Fe] node
        self._available_z_idx = [np.flatnonzero(row) for row in mask]

    @property
    def n_ages(self):
        """Number of ages in the SSP model."""
        return self.ages.size
    
    @property
    def n_metallicities(self):
        """Number of metallicities in the SSP model."""
        return self.metallicities.size

    @property
    def n_alpha_fe(self):
        """Number of [alpha/Fe] values in the SSP model (1 if no grid is set)."""
        if self.alpha_fe is None:
            return 1
        return self.alpha_fe.size

    @property
    def n_ssps(self):
        """Number of SSPs in the model."""
        return self.n_ages * self.n_metallicities * self.n_alpha_fe

    @property
    def ssp_shape(self):
        """Shape of the SSP model."""
        return (self.n_alpha_fe, self.n_metallicities, self.n_ages, self.n_wavelengths)

    @property
    def n_wavelengths(self):
        """Number of wavelength points in the SSP model."""
        return self.wavelength.size
    
    @property
    def L_lambda(self):
        """Spectral energy distribution of each SSP. Each dimension correspond to (metallicity, ages, wavelength).
        Units must be luminosity per wavelength unit per *initial* mass unit (e.g. Lsun / Angstrom / Msun)."""
        return self._L_lambda

    @L_lambda.setter
    def L_lambda(self, l_lamdba):
        check_unit(l_lamdba, u.Lsun / u.Angstrom / u.Msun)
        self._L_lambda = l_lamdba

    @property
    def wavelength(self):
        """Wavelength array associated to the SED of the SSPs."""
        return self._wavelength
    
    @wavelength.setter
    def wavelength(self, wave):
        check_unit(wave, u.Angstrom)
        self._wavelength = wave
    
    @property
    def remnant_mass_frac(self):
        """Return the remnant mass of the SSP model."""
        if hasattr(self, '_remnant_mass_frac'):
            return self._remnant_mass_frac
        else:
            return np.zeros(self.ssp_shape[:-1])
    
    @remnant_mass_frac.setter
    def remnant_mass_frac(self, value):
        """Set the remnant mass of the SSP model."""
        self._remnant_mass_frac = value

    @property
    def returned_mass_frac(self):
        """Return the returned mass of the SSP model."""
        if hasattr(self, '_returned_mass_frac'):
            return self._returned_mass_frac
        else:
            return np.zeros(self.ssp_shape[:-1])

    @returned_mass_frac.setter
    def returned_mass_frac(self, value):
        """Set the returned mass of the SSP model."""
        self._returned_mass_frac = value

    @property
    def current_mass(self):
        """Return the current mass of the SSP model."""
        return 1.0 - self.returned_mass_frac

    @property
    def log_ionising_HI_photons(self):
        """Number of ionising photons of the SSP model in dex(s^-1)."""
        if hasattr(self, '_ionising_HI_photons'):
            return self._ionising_HI_photons
        else:
            return None

    @log_ionising_HI_photons.setter
    def log_ionising_HI_photons(self, value):
        """Set the number of ionising photons of the SSP model."""
        value = check_unit(value, u.dex(u.s**-1 / u.Msun))
        self._ionising_HI_photons = value

    @property
    def log_ionising_HeI_photons(self):
        """Number of ionising photons of the SSP model in dex(s^-1)."""
        if hasattr(self, '_ionising_HeI_photons'):
            return self._ionising_HeI_photons
        else:
            return None

    @log_ionising_HeI_photons.setter
    def log_ionising_HeI_photons(self, value):
        """Set the number of ionising photons of the SSP model."""
        value = check_unit(value, u.dex(u.s**-1 / u.Msun))
        self._ionising_HeI_photons = value
    
    @property
    def log_ionising_HeII_photons(self):
        """Number of ionising photons of the SSP model in dex(s^-1)."""
        if hasattr(self, '_ionising_HeII_photons'):
            return self._ionising_HeII_photons
        else:
            return None

    @log_ionising_HeII_photons.setter
    def log_ionising_HeII_photons(self, value):
        """Set the number of ionising photons of the SSP model."""
        value = check_unit(value, u.dex(u.s**-1 / u.Msun))
        self._ionising_HeII_photons = value

    @property
    def supernova_rate(self):
        """Return the supernova rate of the SSP model."""
        if hasattr(self, '_supernova_rate'):
            return self._supernova_rate
        else:
            return None

    @supernova_rate.setter
    def supernova_rate(self, value):
        """Set the supernova rate of the SSP model."""
        value = check_unit(value, u.s**-1 * u.Msun**-1)
        self._supernova_rate = value

    def get_weights(self, ages, metallicities, masses=None, *, alpha_fe=None):
        """Interpolate a list of SSPs onto the (alpha/Fe, metallicity, age) grid.

        Each input SSP distributes its mass over the (up to) 8 surrounding grid
        nodes. Interpolation is linear in log(age), log(Z) and [alpha/Fe].
        Values outside the grid are clipped to the edge nodes.

        Parameters
        ----------
        ages : np.array or astropy.units.Quantity
            SSP ages to interpolate (Gyr if bare numbers).
        metallicities : np.array or astropy.units.Quantity
            Metallicity associated to each age.
        masses : np.array, astropy.units.Quantity or None, optional
            Stellar mass corresponding to each SSP (Msun if bare numbers).
        alpha_fe : np.array, astropy.units.Quantity or None, optional
            [alpha/Fe] associated to each age (dex if bare numbers).
            Keyword-only. If None, 0 (solar-scaled) is assumed.

        Returns
        -------
        weights : astropy.units.Quantity
            Mass on the SSP grid, shape ``(n_alpha_fe, n_metallicities, n_ages)``,
            in Msun.
        """
        age_idx, weights_age = self.age_interpolation(ages)
        return self.weights_from_age_interpolation(
            age_idx, weights_age, metallicities, masses=masses,
            alpha_fe=alpha_fe)

    def age_interpolation(self, ages):
        """Age-grid part of :meth:`get_weights`.

        This part depends only on the input ages and the SSP age grid, so it can be
        computed once and reused when the same ages are projected many times.

        Parameters
        ----------
        ages : np.array or astropy.units.Quantity
            SSP ages to interpolate (Gyr if bare numbers).

        Returns
        -------
        age_idx : np.ndarray of int
            Index of the upper SSP age node of each input age.
        weights_age : np.ndarray of float
            Weight of the upper node, linear in log(age) and clipped to [0, 1].
        """
        ages = check_unit(ages, u.Gyr).to_value(u.Gyr)
        return _axis_interpolation(self.ages.to_value(u.Gyr), ages, log=True)

    def weights_from_age_interpolation(self, age_idx, weights_age,
                                       metallicities, masses=None, *,
                                       alpha_fe=None):
        """Metallicity, [alpha/Fe] and mass part of :meth:`get_weights`.

        Parameters
        ----------
        age_idx, weights_age : np.ndarray
            Output of :meth:`age_interpolation`.
        metallicities : np.array or astropy.units.Quantity
            Metallicity associated to each age.
        masses : np.array, astropy.units.Quantity or None, optional
            Stellar mass corresponding to each age (Msun if bare numbers).
        alpha_fe : np.array, astropy.units.Quantity or None, optional
            [alpha/Fe] associated to each age (dex if bare numbers).
            Keyword-only. If None, 0 (solar-scaled) is assumed.

        Returns
        -------
        weights : astropy.units.Quantity
            Mass on the SSP grid, shape ``(n_alpha_fe, n_metallicities, n_ages)``,
            in Msun.
        """
        flat_idx, values = self._grid_corners(
            age_idx, weights_age, metallicities, masses, alpha_fe)
        n_alpha_fe, n_z, n_age = (self.n_alpha_fe, self.n_metallicities,
                                  self.n_ages)
        weights = np.bincount(flat_idx.ravel(), weights=values.ravel(),
                              minlength=n_alpha_fe * n_z * n_age)
        return weights.reshape(n_alpha_fe, n_z, n_age) << u.Msun

    def _grid_corners(self, age_idx, weights_age, metallicities, masses,
                      alpha_fe):
        """Flat grid indices and masses of the nodes surrounding each SSP.

        Returns two arrays of shape ``(n_af_corners, n_z_corners,
        n_age_corners, n_ssp)``: the flat index of each node on the
        ``(n_alpha_fe, n_metallicities, n_ages)`` grid and the mass it
        receives. Axes with a single node contribute one corner.
        """
        metallicities = check_unit(
            metallicities, u.dimensionless_unscaled).to_value(
                u.dimensionless_unscaled)
        if alpha_fe is None:
            alpha_fe = 0.
        else:
            alpha_fe = _alpha_fe_values(alpha_fe)
        if masses is None:
            masses = 1.
        else:
            masses = np.asarray(
                check_unit(masses, u.Msun).to_value(u.Msun), dtype=float)

        grid_z = np.asarray(
            self.metallicities.to_value(u.dimensionless_unscaled), dtype=float)
        # Models without an [alpha/Fe] axis are treated as a single node
        grid_alpha_fe = (np.zeros(1) if self.alpha_fe is None
                         else self.alpha_fe.to_value(
                             u.dex(u.dimensionless_unscaled)))
        n_alpha_fe, n_z, n_age = grid_alpha_fe.size, grid_z.size, self.ages.size

        # 1) broadcast all inputs to the same 1D shape
        age_idx, weights_age, metallicities, alpha_fe, masses = (
            np.ravel(a) for a in np.broadcast_arrays(
                age_idx, weights_age, metallicities, alpha_fe, masses))

        # 2) interpolation nodes and weights of each axis, shape (k, n_ssp)
        af_idx, af_w = _axis_corners(
            *_axis_interpolation(grid_alpha_fe, alpha_fe), n_alpha_fe)
        age_idx, age_w = _axis_corners(age_idx, weights_age, n_age)
        z_idx, z_w = self._metallicity_corners(grid_z, metallicities, af_idx)

        # 3) flat indices and masses of the nodes
        flat_idx = ((af_idx[:, None, None] * n_z + z_idx[:, :, None])
                    * n_age + age_idx[None, None, :])
        values = (masses * af_w[:, None, None] * z_w[:, :, None]
                  * age_w[None, None, :])
        return flat_idx, values

    def _metallicity_corners(self, grid_z, metallicities, af_idx):
        """Metallicity nodes and weights for each [alpha/Fe] corner.

        Returns arrays of shape ``(n_af_corners or 1, n_z_corners, n_ssp)``.
        For incomplete grids (see :attr:`available_models`) the metallicity
        interpolation at each [alpha/Fe] node only uses its available nodes.
        """
        if self.available_models is None:
            z_idx, z_w = _axis_corners(
                *_axis_interpolation(grid_z, metallicities, log=True),
                grid_z.size)
            # Same metallicity nodes for every [alpha/Fe] corner
            return z_idx[np.newaxis], z_w[np.newaxis]

        # Interpolate on the available metallicities of each [alpha/Fe] node
        # (a short loop over the alpha/Fe grid, vectorised over the SSPs)
        n_ssp = metallicities.size
        node_idx = np.empty((len(self._available_z_idx), 2, n_ssp), dtype=int)
        node_w = np.empty((len(self._available_z_idx), 2, n_ssp))
        for a, available in enumerate(self._available_z_idx):
            upper, upper_w = _axis_interpolation(
                grid_z[available], metallicities, log=True)
            # Single available node: lower == upper and gets no weight
            node_idx[a, 0] = available[np.maximum(upper - 1, 0)]
            node_idx[a, 1] = available[upper]
            node_w[a, 0] = 1. - upper_w
            node_w[a, 1] = upper_w
        if af_idx.shape[0] == node_idx.shape[0]:
            # Two [alpha/Fe] nodes: the corners are always nodes 0 and 1
            return node_idx, node_w
        # Select the nodes of the [alpha/Fe] node of each corner and SSP
        af_idx = af_idx[:, np.newaxis, :]
        return (np.take_along_axis(node_idx, af_idx, axis=0),
                np.take_along_axis(node_w, af_idx, axis=0))

    def get_ssp_l_lambda(self, age, metallicity, alpha_fe=None):
        """Compute the SED associated to an SSP of a given age and metallicity.

        Parameters
        ----------
        age : float or u.Quantity
            SSP age.
        metallicity : float or u.Quantity
            SSP metallicity
        alpha_fe : float, u.Quantity or None, optional
            SSP [alpha/Fe] (dex if bare number). If None, 0 is assumed.

        Returns
        -------
        sed : u.Quantity
            Spectra energy distribution associated to the SSP.
        """
        weights = self.get_weights(age, metallicity, alpha_fe=alpha_fe)
        return _project_on_grid(weights.to_value(u.Msun), self.L_lambda)

    def get_ssp_logedges(self):
        """Get the edges of the SSP metallicities and ages."""
        logages = np.log10(self.ages / units.yr)
        lim = 1.5 * logages[[0, -1]] - 0.5 * logages[[1, -2]]
        logage_bin_edges = np.hstack(
                [lim[0], (logages[1:] + logages[:-1])/2, lim[1]])

        log_met_bins = np.log10(self.metallicities)
        lim = 1.5 * log_met_bins[[0, -1]] - 0.5 * log_met_bins[[1, -2]]
        logmet_bin_edges = np.hstack(
                [lim[0], (log_met_bins[1:] + log_met_bins[:-1])/2, lim[1]])
        return logmet_bin_edges, logage_bin_edges

    def _regrid_matrix(self, age_bins, metallicity_bins):
        """Interpolation matrix from the SSP grid to new age/metallicity bins.

        Each [alpha/Fe] node is kept. Returns an array of shape
        ``(n_alpha_fe * n_metallicity_bins * n_age_bins, n_ssps)`` whose rows
        hold the weights of the SSP grid nodes for each new SSP.
        """
        grid_alpha_fe = (np.zeros(1) if self.alpha_fe is None
                         else self.alpha_fe.to_value(
                             u.dex(u.dimensionless_unscaled)))
        alpha_fe, metallicities, ages = (a.ravel() for a in np.meshgrid(
            grid_alpha_fe,
            metallicity_bins.to_value(u.dimensionless_unscaled),
            age_bins.to_value(u.Gyr), indexing="ij"))
        age_idx, weights_age = self.age_interpolation(ages)
        flat_idx, values = self._grid_corners(
            age_idx, weights_age, metallicities, None, alpha_fe)
        n_new, n_nodes = ages.size, self.n_ssps
        rows = np.broadcast_to(np.arange(n_new), flat_idx.shape)
        matrix = np.bincount((rows * n_nodes + flat_idx).ravel(),
                             weights=values.ravel(),
                             minlength=n_new * n_nodes)
        return matrix.reshape(n_new, n_nodes)

    @staticmethod
    def _apply_regrid_matrix(matrix, cube, new_grid_shape):
        """Project ``cube`` (SSP axes + one trailing axis) with ``matrix``."""
        n_wl = cube.shape[-1]
        new = matrix @ cube.value.reshape(-1, n_wl)
        return new.reshape(*new_grid_shape, n_wl) << cube.unit

    def regrid(self, age_bins, metallicity_bins, verbose=True):
        """Interpolate the SSP model to a new grid of input ages and metallicities.

        The [alpha/Fe] nodes are kept. After regridding every node has a model.

        Parameters
        ----------
        age_bins : np.array or astropy.units.Quantity
            New SSP ages (Gyr if bare numbers).
        metallicity_bins : np.array or astropy.units.Quantity
            New SSP metallicities.
        """
        if verbose:
            print("[SSP] Interpolating the SSP model to a new grid of ages and metallicities")
        age_bins = check_unit(age_bins, u.Gyr)
        metallicity_bins = check_unit(metallicity_bins, u.dimensionless_unscaled)
        new_shape = (metallicity_bins.size, age_bins.size)
        if self.L_lambda.ndim == 4:
            new_shape = (self.n_alpha_fe,) + new_shape
        new_l_lambda = self._apply_regrid_matrix(
            self._regrid_matrix(age_bins, metallicity_bins), self.L_lambda,
            new_shape)
        if verbose:
            print("New SSP SED shape: ", new_l_lambda.shape)
            print("Updating SSP model metallicities, ages and SED")
        self.metallicities = metallicity_bins
        self.ages = age_bins
        self.available_models = None
        self.L_lambda = new_l_lambda

    def cut_wavelength(self, wl_min=None, wl_max=None, verbose=True):
        """Cut model wavelength edges.
        
        Parameters
        ----------
        wl_min : float or astropy.units.Quantity, optional
            Minimum wavelength value.
        wl_max : float or astropy.units.Quantity, optional
            Maximum wavelength value.
        """
        if wl_min is None:
            wl_min = self.wavelength[0]
        else:
            wl_min = check_unit(wl_min, self.wavelength.unit)
        if wl_max is None:
            wl_max = self.wavelength[-1]
        else:
            wl_max = check_unit(wl_max, self.wavelength.unit)

        cut_pts = np.where((self.wavelength >= wl_min) &
                           (self.wavelength <= wl_max))[0]
        if len(cut_pts) == 0:
            raise NameError(
                'Wavelength cuts {}, {} out of range for array with lims {} {}'
                .format(wl_min, wl_max, self.wavelength.min(),
                        self.wavelength.max())
                            )
        else:
            self.wavelength = self.wavelength[cut_pts]
            self.L_lambda = self.L_lambda[..., cut_pts]
            if verbose:
                print('[SSP] Models cut between {} {}'.format(wl_min, wl_max))

    def interpolate_sed(self, new_wl, verbose=True, log=False, **interp_kwargs):
        """Flux-conserving interpolation.

        Parameters
        ----------
        - new_wl: bin centers of the new interpolated points.
        """
        new_wl = check_unit(new_wl, self.wavelength.unit)

        if new_wl.size == self.wavelength.size and (
            self.wavelength.value == new_wl.value).all():
            print("[SSP] SSP already sampled in target wavelength grid")
            return

        if verbose:
            print('[SSP] Interpolating SSP SEDs')

        if log:
            target_wl = np.log(new_wl.to_value(self.wavelength.unit))
            ref_wl = np.log(self.wavelength.value)
        else:
            target_wl = new_wl
            ref_wl = self.wavelength

        self.L_lambda = _resample_spectra(target_wl, ref_wl, self.L_lambda,
                                          **interp_kwargs)
        self.wavelength = new_wl

    def get_mass_lum_ratio(self, wl_range):
        """Compute the mass-to-light ratio within a wavelength range."""
        if not isinstance(wl_range, u.Quantity):
            print("Assuming that input wavelength range has same units as wavelength")
            wl_range = np.array(wl_range) * self.wavelength.unit
        pts = np.where((self.wavelength >= wl_range[0]) &
                       (self.wavelength <= wl_range[1]))[0]
        return 1 / np.mean(self.L_lambda[..., pts] * self.wavelength[pts],
                           axis=-1)
    
    def get_specific_mass_lum_ratio(self, wl_range):
        """Compute the mass-to-light ratio per wavelength unit within a wavelength range."""
        if not isinstance(wl_range, u.Quantity):
            print("Assuming that input wavelength range has same units as wavelength")
            wl_range = np.array(wl_range) * self.wavelength.unit
        pts = np.where((self.wavelength >= wl_range[0]) &
                       (self.wavelength <= wl_range[1]))[0]
        return 1 / np.mean(self.L_lambda[..., pts], axis=-1)
    
    def get_ionising_photon_rate(self, species='HI'):
        """Compute the ionising photon rate of the SSP model for a given species.
        
        Parameters
        ----------
        species : str, optional
            Species for which to compute the ionising photon rate. Must be one of 'HI', 'HeI' or 'HeII'. Default is 'HI'.
        
        Returns
        -------
        photon_rate : astropy.units.Quantity
            Ionising photon rate of the SSP model for the given species in units of s^-1 / Msun.
        """
        
        # Integrate the SED up to 912 AA
        if species == 'HI':
            wl_limit = 912 * u.Angstrom
        elif species == 'HeI':
            wl_limit = 504 * u.Angstrom
        elif species == 'HeII':
            wl_limit = 228 * u.Angstrom
        else:
            raise ValueError("Species must be one of 'HI', 'HeI' or 'HeII'")
        
        pts = np.where(self.wavelength <= wl_limit)[0]

        # with float32 NumPy >= 2 casts 1e40 to float32 (inf)
        q_lambda = (
            self.L_lambda[..., pts].astype(np.float64).to("erg / (s * Angstrom * Msun)") / 1e40 * self.wavelength.to("Angstrom")[pts]
        ) / (constants.h.to("erg s") * constants.c.to("Angstrom/s"))
        photon_rate = trapz(q_lambda, self.wavelength[pts], axis=-1).to(
            u.s**-1 / u.Msun)

        # Missing models (zero SED) give log Q = -inf
        with np.errstate(divide='ignore'):
            log_q = np.log10(photon_rate.to_value(u.s**-1 / u.Msun)) + 40 << u.dex(u.s**-1 / u.Msun)
        if species == 'HI':
            self.log_ionising_HI_photons = log_q
        elif species == 'HeI':
            self.log_ionising_HeI_photons = log_q
        elif species == 'HeII':
            self.log_ionising_HeII_photons = log_q

        return photon_rate.to_value(u.s**-1 / u.Msun) << 1e40 * u.s**-1 / u.Msun

    def compute_photometry(self, filter_list, z_obs=0.0, verbose=True):
        """Compute the SSP synthetic photometry of a set of filters.
        
        Parameters
        ----------
        filter_list: list of pst.observable.Filter
            A list of photometric filters.

        Returns
        -------
        photometry: np.ndarray
            Array storing the photometry. The dimensions correspond to
            filter, metallicity and age.
        """
        if verbose:
            print("Computing synthetic photometry for SSP model")
        self.photometry = np.zeros((len(filter_list),
                                    *self.L_lambda.shape[:-1])) * u.Jy / u.Msun
        self.photometry_filters = filter_list
        for ith, f in enumerate(filter_list):
            f.interpolate(self.wavelength * (1 + z_obs))
            flux, _ = f.get_fnu(
                    self.L_lambda  * u.Msun / 4 / np.pi / (10 * u.pc)**2,
                    mask_nan=False)
            flux /= 1 + z_obs
            self.photometry[ith] = flux.to('Jy') / u.Msun
        return self.photometry

    def copy(self):
        """Return a copy of the SSP model."""
        return deepcopy(self)

    def to_pickle(self, filename):
        """Save the SSP model to a pickle file."""
        import pickle
        with open(filename, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_pickle(cls, filename):
        """Load an SSP model from a pickle file."""
        import pickle
        with open(filename, 'rb') as f:
            ssp = pickle.load(f)
        
        if not isinstance(ssp, cls):
            raise ValueError("Loaded object is not an instance of {}".format(cls.__name__))
        return ssp


class SSPwithCloudyGasModel(SSPBase):
    """Mixin class for SSP models that include gas emission computed with Cloudy.
    
    The gas emission SED is expected to be in the same units as the stellar SED
        (e.g. Lsun / Angstrom / Msun) and sampled in the same wavelength grid as the stellar SED.
        
    The model dimensions are `(log_u, metallicities, ages, wavelength)`.
    """

    def _expected_ssp_cube_shape(self):
        return (self.metallicities.size, self.ages.size, self.wavelength.size)

    def _validate_selected_cube_shape(self, value, name):
        expected_shape = self._expected_ssp_cube_shape()
        if value.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}; got {value.shape}")

    def _validate_grid_shape(self, value, name):
        expected_tail = self._expected_ssp_cube_shape()
        if value.ndim != 4:
            raise ValueError(
                f"{name} must have 4 dimensions (log_u, metallicity, age, wavelength); got {value.ndim}")
        if value.shape[1:] != expected_tail:
            raise ValueError(
                f"{name} must have shape (n_log_u, {expected_tail[0]}, {expected_tail[1]}, {expected_tail[2]}); got {value.shape}")
        if self.log_u_array is not None and value.shape[0] != self.log_u_array.size:
            raise ValueError(
                f"{name} first dimension ({value.shape[0]}) must match log_u_array size ({self.log_u_array.size})")

    def disable_gas_sed(self):
        """Disable the gas emission SED of the Cloudy model."""
        self._gas_L_lambda = None
        self._transmission = None
        # update _L_lambda to reflect the change
        self._update_total_sed()

    def enable_gas_sed(self):
        """Enable the gas emission SED of the Cloudy model."""
        if not self._has_gas_model():
            raise ValueError(
                "Gas model cannot be enabled because gas_L_lambda_grid, gas_transmission_grid and log_u_array are not all defined")
        if self.log_u is None:
            raise ValueError(
                "Gas model cannot be enabled because log_u is not defined")
        self._select_log_u_model(self.log_u)

    def _has_gas_model(self):
        return (self.gas_L_lambda_grid is not None
                and self.gas_transmission_grid is not None
                and self.log_u_array is not None)

    def _update_total_sed(self):
        if not hasattr(self, '_stellar_L_lambda'):
            return

        if self.gas_L_lambda is None or self.transmission is None:
            self._L_lambda = self._stellar_L_lambda
            return

        self._validate_selected_cube_shape(self.gas_L_lambda, "gas_L_lambda")
        self._validate_selected_cube_shape(self.transmission, "transmission")

        self._L_lambda = self._stellar_L_lambda * self.transmission + self.gas_L_lambda

    def _select_log_u_model(self, value):
        if self.log_u_array is None or self.log_u_array.size == 0:
            raise ValueError("log_u_array must be defined before selecting a gas model")

        log_u_array = self.log_u_array
        if value <= log_u_array[0]:
            lower_idx = upper_idx = 0
            weight = 0.0
        elif value >= log_u_array[-1]:
            lower_idx = upper_idx = log_u_array.size - 1
            weight = 0.0
        else:
            upper_idx = np.searchsorted(log_u_array, value, side='right')
            lower_idx = upper_idx - 1
            delta = log_u_array[upper_idx] - log_u_array[lower_idx]
            weight = ((value - log_u_array[lower_idx]) / delta).value

        self._gas_L_lambda = (
            self.gas_L_lambda_grid[lower_idx] * (1 - weight)
            + self.gas_L_lambda_grid[upper_idx] * weight
        )
        self._transmission = (
            self.gas_transmission_grid[lower_idx] * (1 - weight)
            + self.gas_transmission_grid[upper_idx] * weight
        )
        self._update_total_sed()

    def _regrid_cube(self, cube, matrix, new_grid_shape):
        """Regrid a ``(log_u, metallicity, age, wavelength)`` cube."""
        return np.stack([self._apply_regrid_matrix(matrix, cube_k, new_grid_shape)
                         for cube_k in cube])

    def _interpolate_cube_wavelength(self, cube, new_wl, log=False,
                                     conserve_flux=True, **interp_kwargs):
        if log:
            target_wl = np.log(new_wl.to_value(self.wavelength.unit))
            ref_wl = np.log(self.wavelength.value)
        else:
            target_wl = new_wl
            ref_wl = self.wavelength

        if conserve_flux:
            return _resample_spectra(target_wl, ref_wl, cube, **interp_kwargs)
        new_cube = np.empty((*cube.shape[:-1], new_wl.size), dtype=np.float32) * cube.unit
        for index in np.ndindex(cube.shape[:-1]):
            new_cube[index] = np.interp(
                np.asarray(target_wl), np.asarray(ref_wl), cube[index].value,
                left=cube[index].value[0], right=cube[index].value[-1]) * cube.unit
        return new_cube

    @property
    def include_lines(self):
        """Return whether the SSP model includes emission lines."""
        if hasattr(self, '_include_lines'):
            return self._include_lines
        else:
            return None
    
    @include_lines.setter
    def include_lines(self, value):
        """Set whether the SSP model includes emission lines."""
        if not isinstance(value, bool):
            raise ValueError("include_lines must be a boolean value")
        self._include_lines = value

    @property
    def log_u(self):
        """Return the ionisation parameter of the SSP model."""
        if hasattr(self, '_log_u'):
            return self._log_u
        else:
            return None
    
    @log_u.setter
    def log_u(self, value):
        """Set the ionisation parameter of the SSP model."""
        value = check_unit(value, u.dex(u.dimensionless_unscaled))
        self._log_u = value
        self._select_log_u_model(value)

    @property
    def log_u_array(self):
        """Return the ionisation parameter array of the Cloudy model."""
        if hasattr(self, '_log_u_array'):
            return self._log_u_array
        else:
            return None

    @log_u_array.setter
    def log_u_array(self, value):
        """Set the ionisation parameter array of the Cloudy model."""
        value = check_unit(value, u.dex(u.dimensionless_unscaled))
        if value.ndim != 1:
            raise ValueError("log_u_array must be one-dimensional")
        if value.size == 0:
            raise ValueError("log_u_array cannot be empty")
        if np.any(np.diff(value.value) <= 0):
            raise ValueError("log_u_array must be strictly increasing")
        if self.gas_L_lambda_grid is not None and self.gas_L_lambda_grid.shape[0] != value.size:
            raise ValueError(
                f"log_u_array size ({value.size}) must match gas_L_lambda_grid first dimension ({self.gas_L_lambda_grid.shape[0]})")
        if self.gas_transmission_grid is not None and self.gas_transmission_grid.shape[0] != value.size:
            raise ValueError(
                f"log_u_array size ({value.size}) must match gas_transmission_grid first dimension ({self.gas_transmission_grid.shape[0]})")
        self._log_u_array = value

    @property
    def gas_L_lambda_grid(self):
        """Return the gas emission SED grid of the Cloudy model."""
        if hasattr(self, '_gas_L_lambda_grid'):
            return self._gas_L_lambda_grid
        else:
            return None
    
    @gas_L_lambda_grid.setter
    def gas_L_lambda_grid(self, value):
        """Set the gas emission SED grid of the Cloudy model."""
        value = check_unit(value, self.stellar_L_lambda.unit)
        self._validate_grid_shape(value, "gas_L_lambda_grid")

        self._gas_L_lambda_grid = value

    @property
    def gas_transmission_grid(self):
        """Return the gas transmission grid of the Cloudy model."""
        if hasattr(self, '_gas_transmission_grid'):
            return self._gas_transmission_grid
        else:
            return None

    @gas_transmission_grid.setter
    def gas_transmission_grid(self, value):
        """Set the gas transmission grid of the Cloudy model."""
        value = check_unit(value, u.dimensionless_unscaled)
        self._validate_grid_shape(value, "gas_transmission_grid")

        self._gas_transmission_grid = value

    @property
    def gas_L_lambda(self):
        """Return the gas emission SED of the Cloudy model."""
        if hasattr(self, '_gas_L_lambda'):
            return self._gas_L_lambda
        else:
            return None

    @property
    def stellar_L_lambda(self):
        """Return the stellar SED of the SSP model."""
        if hasattr(self, '_stellar_L_lambda'):
            return self._stellar_L_lambda
        return None
    
    @stellar_L_lambda.setter
    def stellar_L_lambda(self, value):
        """Set the stellar SED of the SSP model."""
        value = check_unit(value, u.Lsun / u.Angstrom / u.Msun)
        self._stellar_L_lambda = value
        self._update_total_sed()

    @property
    def transmission(self):
        """Return the gas transmission of the Cloudy model."""
        if hasattr(self, '_transmission'):
            return self._transmission
        else:
            return None
    
    @transmission.setter
    def transmission(self, value):
        """Set the gas transmission of the Cloudy model."""
        value = check_unit(value, u.dimensionless_unscaled)
        self._validate_selected_cube_shape(value, "transmission")

        self._transmission = value

    @property
    def L_lambda(self):
        """Return the total SED of the SSP model, including both stellar and gas emission."""
        if hasattr(self, '_L_lambda'):
            return self._L_lambda
        return self.stellar_L_lambda

    @L_lambda.setter
    def L_lambda(self, value):
        """Set the stellar SED of the SSP model."""
        self.stellar_L_lambda = value

    def regrid(self, age_bins, metallicity_bins, verbose=True):
        if verbose:
            print("[SSP] Interpolating the SSP model to a new grid of ages and metallicities")
        age_bins = check_unit(age_bins, u.Gyr)
        metallicity_bins = check_unit(metallicity_bins, u.dimensionless_unscaled)

        matrix = self._regrid_matrix(age_bins, metallicity_bins)
        new_shape = (metallicity_bins.size, age_bins.size)
        new_stellar_l_lambda = self._apply_regrid_matrix(
            matrix, self.stellar_L_lambda, new_shape)
        if verbose:
            print("New SSP SED shape: ", new_stellar_l_lambda.shape)

        if self._has_gas_model():
            new_gas_l_lambda_grid = self._regrid_cube(
                self.gas_L_lambda_grid, matrix, new_shape)
            new_gas_transmission_grid = self._regrid_cube(
                self.gas_transmission_grid, matrix, new_shape)

        if verbose:
            print("Updating SSP model metallicities, ages and SED")
        self.metallicities = metallicity_bins
        self.ages = age_bins
        self._stellar_L_lambda = new_stellar_l_lambda

        if self._has_gas_model():
            self._gas_L_lambda_grid = new_gas_l_lambda_grid
            self._gas_transmission_grid = new_gas_transmission_grid
            self._select_log_u_model(self.log_u)
        else:
            self._update_total_sed()

    def cut_wavelength(self, wl_min=None, wl_max=None, verbose=True):
        if wl_min is None:
            wl_min = self.wavelength[0]
        else:
            wl_min = check_unit(wl_min, self.wavelength.unit)
        if wl_max is None:
            wl_max = self.wavelength[-1]
        else:
            wl_max = check_unit(wl_max, self.wavelength.unit)

        cut_pts = np.where((self.wavelength >= wl_min) &
                           (self.wavelength <= wl_max))[0]
        if len(cut_pts) == 0:
            raise NameError(
                'Wavelength cuts {}, {} out of range for array with lims {} {}'.format(
                    wl_min, wl_max, self.wavelength.min(), self.wavelength.max()))

        new_stellar_l_lambda = self.stellar_L_lambda[:, :, cut_pts]
        if self._has_gas_model():
            new_gas_l_lambda_grid = self.gas_L_lambda_grid[:, :, :, cut_pts]
            new_gas_transmission_grid = self.gas_transmission_grid[:, :, :, cut_pts]
        self.wavelength = self.wavelength[cut_pts]
        self._stellar_L_lambda = new_stellar_l_lambda

        if self._has_gas_model():
            self._gas_L_lambda_grid = new_gas_l_lambda_grid
            self._gas_transmission_grid = new_gas_transmission_grid
            self._select_log_u_model(self.log_u)
        else:
            self._update_total_sed()

        if verbose:
            print('[SSP] Models cut between {} {}'.format(wl_min, wl_max))

    def interpolate_sed(self, new_wl, verbose=True, log=False, **interp_kwargs):
        new_wl = check_unit(new_wl, self.wavelength.unit)

        if new_wl.size == self.wavelength.size and (
            self.wavelength.value == new_wl.value).all():
            print("[SSP] SSP already sampled in target wavelength grid")
            return

        if verbose:
            print('[SSP] Interpolating SSP SEDs')

        new_stellar_l_lambda = self._interpolate_cube_wavelength(
            self.stellar_L_lambda, new_wl, log=log, **interp_kwargs)
        if self._has_gas_model():
            new_gas_l_lambda_grid = self._interpolate_cube_wavelength(
                self.gas_L_lambda_grid, new_wl, log=log, **interp_kwargs)
            new_gas_transmission_grid = self._interpolate_cube_wavelength(
                self.gas_transmission_grid, new_wl, log=log,
                conserve_flux=False, **interp_kwargs)
        self.wavelength = new_wl
        self._stellar_L_lambda = new_stellar_l_lambda

        if self._has_gas_model():
            self._gas_L_lambda_grid = new_gas_l_lambda_grid
            self._gas_transmission_grid = new_gas_transmission_grid
            self._select_log_u_model(self.log_u)
        else:
            self._update_total_sed()


class PopStar(SSPBase):
    """
    PopStar SSP models (Mollá et al. 2009).

    This class represents the PopStar evolutionary synthesis models for simple
    stellar populations as presented in Mollá et al. (2009). It provides
    access to spectral energy distributions (SEDs) across a range of metallicities
    and ages, optionally including nebular emission.

    Parameters
    ----------
    IMF : str
        Initial Mass Function name. Must be one of the supported IMFs listed below:

        - 'sal' : Salpeter (1955)
        - 'fer' : Ferrini, Penco & Palla (1990)
        - 'kro' : Kroupa (2002)
        - 'cha' : Chabrier (2003)

        This keyword is used to select the corresponding PopStar model files.
    nebular : bool, optional
        If True, include nebular emission in the SEDs. Default is False, meaning
        only the stellar continuum is considered.
    path : str or None, optional
        Filesystem path to the PopStar model data. If None (default), the package
        default path plus 'PopStar' subdirectory is used.
    verbose : bool, optional
        If True (default), print informational messages during initialization.

    Example
    -------
    Initialize with the desired IMF and nebular option:

    >>> from pst.SSP import PopStar
    >>> help(PopStar) # Retrieve the class documentation
    >>> popstar = PopStar(IMF="cha", nebular=True) # Initialise the model
    >>> print(popstar.wavelength)
    <Quantity [91. , 94. , 96. , ..., 1200000., 1400000., 1600000.] Angstrom>
    >>> oldest_sed = popstar.L_lambda[-1, -1] # Get the SED of the oldest SSP with highest metallicity

    Notes
    -----
    - The PopStar models cover metallicities from 0.0001 to 0.05 and ages spanning from
      10^5 to ~10^10 years.
    - Nebular emission is included only if `nebular=True` is set.
    - Model files are expected to be in compressed FITS format with specific naming
      conventions as per Mollá et al. 2009.

    For more details see the :class:`SSPBase` base class documentation.

    References
    ----------
    Mollá, M., García-Vargas, M. L., & Bressan, A. (2009). PopStar I: evolutionary synthesis model description. `MNRAS, 398(1), 451-470 <https://academic.oup.com/mnras/article/398/1/451/1099698>`_.
    `Fractal data repository <https://www.fractal-es.com/PopStar/>`_
    """
    def __init__(self, IMF, nebular=False, path=None, verbose=True):
        if path is None:
            self.path = os.path.join(self.default_path, 'PopStar')
        else:
            self.path = path
        self.imf = IMF
        self.metallicities = np.array([0.0001, 0.0004, 0.004, 0.008, 0.02,
                                       0.05]) * units.dimensionless_unscaled
        self.log_ages_yr = np.array([5.00, 5.48, 5.70, 5.85, 6.00, 6.10, 6.18,
                                     6.24, 6.30, 6.35, 6.40, 6.44, 6.48, 6.51,
                                     6.54, 6.57, 6.60, 6.63, 6.65, 6.68, 6.70,
                                     6.72, 6.74, 6.76, 6.78, 6.81, 6.85, 6.86,
                                     6.88, 6.89, 6.90, 6.92, 6.93, 6.94, 6.95,
                                     6.97, 6.98, 6.99, 7.00, 7.04, 7.08, 7.11,
                                     7.15, 7.18, 7.20, 7.23, 7.26, 7.28, 7.30,
                                     7.34, 7.38, 7.41, 7.45, 7.48, 7.51, 7.53,
                                     7.56, 7.58, 7.60, 7.62, 7.64, 7.66, 7.68,
                                     7.70, 7.74, 7.78, 7.81, 7.85, 7.87, 7.90,
                                     7.93, 7.95, 7.98, 8.00, 8.30, 8.48, 8.60,
                                     8.70, 8.78, 8.85, 8.90, 8.95, 9.00, 9.18,
                                     9.30, 9.40, 9.48, 9.54, 9.60, 9.65, 9.70,
                                     9.74, 9.78, 9.81, 9.85, 9.90, 9.95, 10.00,
                                     10.04, 10.08, 10.11, 10.12, 10.13, 10.14,
                                     10.15, 10.18]) * units.dimensionless_unscaled
        self.ages = 10**self.log_ages_yr * units.yr
        if verbose:
            print("> Initialising Popstar models (IMF='"+IMF+"')")
        # isochrone age in delta [log(tau)]=0.01
        if nebular:
            column = "_total"
            if verbose:
                print('--> Including NEBULAR emission')
        else:
            column = "_stellar"
            if verbose:
                print('--> Only stellar continuum')

        with fits.open(
            os.path.join(self.path, f"popstar_{IMF.lower()}_0.15_100.fits.gz")
            ) as hdul:
            self.wavelength = hdul[1].data["wavelength"] * u.Unit(
                hdul[1].header["TUNIT1"])
            self.wavelength = convert_wavelength_medium(
                self.wavelength, "air", self.wavelength_medium)

            self.L_lambda = np.empty(
                shape=(self.metallicities.size, self.log_ages_yr.size,
                    self.wavelength.size), dtype=np.float32
                    ) * u.Unit(hdul[2].header["TUNIT1"])

            for i, Z in enumerate(self.metallicities.value):
                table = hdul["SED_Z_0.{:04.0f}".format(Z*1e4)].data
                for j, age in enumerate(self.log_ages_yr.value):
                    self.L_lambda[i][j] = table[
                        "logage_yr_{:02.2f}".format(age)
                        + column] * self.L_lambda.unit


class PyPopStar(SSPBase):
    """PyPopStar SSP models (Millán-Irigoyen et al. 2021).

    This class represents the PyPopStar simple stellar population (SSP) models
    as described in Millán-Irigoyen et al. (2021). It provides spectral energy
    distributions (SEDs) for a range of metallicities and ages, optionally
    including nebular emission.

    Parameters
    ----------
    IMF : str
        Initial Mass Function identifier. Must be one of the supported IMFs:

        - 'KRO' : Kroupa (2002)
        - 'SAL' : Salpeter (1955)
        - 'CHA' : Chabrier (2003)
        This keyword selects the corresponding model subdirectory and file set.
    nebular : bool, optional
        If True, nebular emission is included in the SEDs. Default is False,
        meaning only the stellar continuum is included.
    path : str or None, optional
        Filesystem path to the PyPopStar model data. If None (default), the
        package default path plus 'PyPopStar' and IMF subdirectories are used.
    verbose : bool, optional
        If True (default), prints informational messages during initialization.

    Example
    -------
    Initialize the PyPopStar model with a chosen IMF and nebular emission option:

    >>> from pst.SSP import PyPopStar
    >>> psp = PyPopStar(IMF='KRO', nebular=False)
    >>> print(psp.wavelength)
    <Quantity [ ... ] Angstrom>
    >>> sed_example = psp.L_lambda[0, 0]  # SED for lowest metallicity, youngest age

    Notes
    -----
    - PyPopStar models cover metallicities from 0.004 to 0.05 and ages spanning
      approximately 10^5 to 10^10 years.
    - Nebular emission is included only if `nebular=True`.
    - Model files must follow the naming convention:
      `'SSP-{IMF}_Z{metallicity}_logt{log_age}.fits'`.

    For additional details, see the :class:`SSPBase` base class documentation.

    References
    ----------
    Millán-Irigoyen, I.; Mollá, M.; Cerviño, M.; et al. (2021). HR-PYPOPSTAR: high-wavelength-resolution stellar populations evolutionary synthesis model `MNRAS, 506 (4), 4781-4799 <https://ui.adsabs.harvard.edu/abs/2021MNRAS.506.4781M/abstract>`_.

    `Fractal data repository <https://www.fractal-es.com/PopStar/>`_
    """
    def __init__(self, IMF, nebular=False, path=None, verbose=True):
        if path is None:
            self.path = os.path.join(self.default_path, 'PyPopStar', IMF)
        else:
            self.path = path
        self.imf = IMF
        self.metallicities = np.array([0.004, 0.008, 0.02, 0.05]
                                      ) * units.dimensionless_unscaled
        self.log_ages_yr = np.array([
        5.,  5.48,  5.7 ,  5.85,  6.  ,  6.1 ,  6.18,  6.24,  6.3 ,
        6.35,  6.4 ,  6.44,  6.48,  6.51,  6.54,  6.57,  6.6 ,  6.63,
        6.65,  6.68,  6.7 ,  6.72,  6.74,  6.76,  6.78,  6.81,  6.85,
        6.86,  6.88,  6.89,  6.9 ,  6.92,  6.93,  6.94,  6.95,  6.97,
        6.98,  6.99,  7.  ,  7.04,  7.08,  7.11,  7.15,  7.18,  7.2 ,
        7.23,  7.26,  7.28,  7.3 ,  7.34,  7.38,  7.41,  7.45,  7.48,
        7.51,  7.53,  7.56,  7.58,  7.6 ,  7.62,  7.64,  7.66,  7.68,
        7.7 ,  7.74,  7.78,  7.81,  7.85,  7.87,  7.9 ,  7.93,  7.95,
        7.98,  8.  ,  8.3 ,  8.48,  8.6 ,  8.7 ,  8.78,  8.85,  8.9 ,
        8.95,  9.  ,  9.18,  9.3 ,  9.4 ,  9.48,  9.54,  9.6 ,  9.65,
        9.7 ,  9.74,  9.78,  9.81,  9.85,  9.9 ,  9.95, 10.  , 10.04,
       10.08, 10.11, 10.12, 10.13, 10.14, 10.15, 10.18]
       ) * units.dimensionless_unscaled
        self.ages = 10**self.log_ages_yr  * units.yr
        # isochrone age in delta [log(tau)]=0.01
        # self.wavelength = np.loadtxt(os.path.join(self.path, 'KRO', 'sp',
        #                                           'sp_z0.004_logt05.00.dat'),
        #                              dtype=float, usecols=(0,), unpack=True
        #                              ) * u.Angstrom
        header = 'SSP-{}'.format(IMF)
        if nebular:
            if verbose:
                print("> Initialising PyPopstar models (neb em) (IMF='"
                      + IMF + "')")
            column = 'flux_total'
        else:
            if verbose:
                print("> Initialising PyPopstar models (no neb em) (IMF='"
                      + IMF + "')")
            column = 'flux_stellar'
        with fits.open(os.path.join(self.path, header+'_Z{:03.3f}_logt{:05.2f}.fits'.format(
                self.metallicities.value[0], self.log_ages_yr.value[0]))
                       ) as hdul:
            self.wavelength = hdul[1].data['wavelength'] * units.Angstrom # Angstrom
            self.wavelength = convert_wavelength_medium(
                self.wavelength, "air", self.wavelength_medium)

        self.L_lambda = np.empty(
            shape=(self.metallicities.size, self.log_ages_yr.size,
                   self.wavelength.size), dtype=np.float32) * u.Lsun / u.Angstrom / u.Msun

        for i, Z in enumerate(self.metallicities.value):
            for j, age in enumerate(self.log_ages_yr.value):
                filename = header+'_Z{:03.3f}_logt{:05.2f}.fits'.format(Z, age)
                file = os.path.join(self.path, filename)
                with fits.open(file) as hdul:
                    self.L_lambda[i][j] = hdul[1].data[column] * self.L_lambda.unit
                    hdul.close()
        # Avoid 0 flux
        self.L_lambda[self.L_lambda <= 0] += self.L_lambda[self.L_lambda > 0].min()


class BC03_2003(SSPBase):
    """
    BC03 SSP models (Bruzual & Charlot 2003, original version).

    This class implements the 2003 version of the Bruzual & Charlot (BC03)
    evolutionary synthesis models. It supports both the STELIB and BaSeL stellar
    spectral libraries and various IMFs.

    Parameters
    ----------
    isochrone : str, optional
        Isochrone set to use:'Padova1994' (default) or 'Padova2000'.
    model : str, optional
        Stellar spectral library. Must be one of:

        - 'BaSeL'  : Low-resolution spectra
        - 'STELIB' : High-resolution spectra

        Case-insensitive. Default is 'BaSeL'.
    imf : str, optional
        Initial Mass Function. Must be one of:

        - 'chabrier' or 'cha' : Chabrier (2003)
        - 'salpeter' or 'sal' : Salpeter (1955)
        - 'kroupa' or 'kro'    : Kroupa (2002)

        Case-insensitive. Default is 'chabrier'.
    path : str or None, optional
        Filesystem path to the BC03 model data. If None (default), the package
        default path is used.
    verbose : bool, optional
        If True (default), print informational messages during initialization.

    Example
    -------
    Create a BC03 SSP object using the Chabrier IMF and BaSeL library:

    >>> from pst.SSP import BC03_2003
    >>> ssp = BC03_2003(model='BaSeL', imf='Chabrier')
    >>> print(ssp.wavelength)
    <Quantity [ ... ] Angstrom>
    >>> sed = ssp.L_lambda[0, -1]  # SED for lowest metallicity and oldest age

    Notes
    -----
    - This implementation loads the original 2003 release of BC03.
    - Supported metallicities (Padova1994 isochrones):

        - 'm22': Z = 0.0001
        - 'm32': Z = 0.0004
        - 'm42': Z = 0.004
        - 'm52': Z = 0.008
        - 'm62': Z = 0.02
        - 'm72': Z = 0.05

    - SEDs are read from FITS files with filenames of the form:
      `bc2003_{res}_{metallicity}_{imf}_ssp.fits`
    - Units for `L_lambda` are Lsun / Angstrom / Msun.
    - Ages are loaded from a standard time grid provided in `TIME_SCALE.DAT`.

    See also
    --------
    :class:`SSPBase` : Base class for all SSP models.

    References
    ----------
    Bruzual, G. & Charlot, S. (2003).
    Stellar population synthesis at the resolution of 2003.
    `MNRAS, 344(4), 1000–1028 <https://ui.adsabs.harvard.edu/abs/2003MNRAS.344.1000B/abstract>`_.

    `Gustavo Bruzual page <https://www.bruzual.org/>`_
    """
    _metallicity_map = {
     # Padova1994
    'm22': 0.0001,
    'm32': 0.0004,
    'm42': 0.004,
    'm52': 0.008,
    'm62': 0.02,
    'm72': 0.05,
    #'m82': 0.1  Not available in the 2003 version
    }
    _resolution = {'BaSeL': 'lr', 'stelib': 'hr'}
    
    def __init__(self, isochrone='Padova1994', model='BaSeL',
                 imf='Chabrier', path=None, verbose=True) -> None:
        self.isochrone = isochrone
        self.model, model_key = self._parse_model(model)
        self.imf, imf_key = self._parse_imf(imf)

        if path is None:
            self.path = os.path.join(self.default_path,
                                     'BC03', 'bc03_2003ver', "bc03",
                                     self.isochrone, self.imf)
        else:
            self.path = path

        if verbose:
            print(f"> Initialising BC03 model {self.model} (IMF={self.imf})")
        self.metallicities = np.array(list(self._metallicity_map.values())
                                      ) * units.dimensionless_unscaled
        self.ages = np.loadtxt(
            os.path.join(self.default_path, 'BC03', 'TIME_SCALE.DAT')
            ) * units.yr

        self.log_ages_yr = np.log10(self.ages / units.yr)

        load_wavelength = False
        for i, metallicity_key in enumerate(self._metallicity_map.keys()):
            fits_path = os.path.join(
                self.path, f"bc2003_{self._resolution[model_key]}_{metallicity_key}_{imf_key}_ssp.fits")
            table = Table.read(fits_path)
            if not load_wavelength:
                self.wavelength = table['wavelength'].value * u.angstrom
                self.wavelength = convert_wavelength_medium(
                    self.wavelength, "air", self.wavelength_medium)
                self.L_lambda = np.zeros((self.metallicities.size, self.ages.size,
                                          self.wavelength.size))  * u.Lsun / u.Angstrom / u.Msun
                load_wavelength = True
            table.remove_column("wavelength")
            for j, column in enumerate(table.itercols()):
                self.L_lambda[i, j] = column.value * self.L_lambda.unit

    def _parse_model(self, model):
        if 'basel' in model.lower():
            model = 'BaSeL'
            key = 'BaSeL'
        elif 'stelib' in model.lower():
            model = 'stelib'
            key = 'stelib'
        else:
            raise NameError(f"Unrecognized model: {model}.\n"
                             + "Select Basel or Stelib")
        return model, key

    def _parse_imf(self, imf):
        if 'cha' in imf.lower():
            imf = 'chabrier'
            key = 'chab'
        elif 'sal' in imf.lower():
            imf = 'salpeter'
            key = 'salp'
        elif 'kro' in imf.lower():
            imf = 'kroupa'
            key = 'kro'
        else:
            raise NameError(f"Unrecognized IMF: {imf}.\n"
                             + "Select Chabrier, Salpeter or Kroupa")
        return imf, key


class BC03_2013(SSPBase):
    """
    BC03 SSP models (Bruzual & Charlot 2003, 2013 updated version).

    This class implements the updated 2013 version of the Bruzual & Charlot (BC03)
    simple stellar population (SSP) models, using improved coverage of high
    metallicities and updated isochrone input. It supports both the STELIB and
    BaSeL stellar spectral libraries and several initial mass functions (IMFs).

    Parameters
    ----------
    isochrone : str, optional
        Isochrone set to use. Currently only 'Padova1994' is supported (default).
    model : str, optional
        Stellar spectral library. Must be one of:

        - 'BaSeL'  : Low-resolution spectra
        - 'STELIB' : High-resolution spectra

        Case-insensitive. Default is 'BaSeL'.
    imf : str, optional
        Initial Mass Function. Must be one of:

        - 'chabrier' or 'cha' : Chabrier (2003)
        - 'salpeter' or 'sal' : Salpeter (1955)
        - 'kroupa' or 'kro'    : Kroupa (2002)

        Case-insensitive. Default is 'chabrier'.
    path : str or None, optional
        Filesystem path to the BC03 model data. If None (default), the package
        default path is used.
    verbose : bool, optional
        If True (default), print informational messages during initialization.

    Example
    -------
    Create a BC03 SSP object using the Chabrier IMF and BaSeL library:

    >>> from pst.SSP import BC03_2013
    >>> ssp = BC03_2013(model='BaSeL', imf='Chabrier')
    >>> print(ssp.wavelength)
    <Quantity [ ... ] Angstrom>
    >>> sed = ssp.L_lambda[0, -1]  # SED for lowest metallicity and oldest age

    Notes
    -----
    - This version extends the original 2003 release by including an additional
      high-metallicity track (Z = 0.1).
    - Supported metallicities (Padova1994 isochrones):

        - 'm22': Z = 0.0001
        - 'm32': Z = 0.0004
        - 'm42': Z = 0.004
        - 'm52': Z = 0.008
        - 'm62': Z = 0.02
        - 'm72': Z = 0.05
        - 'm82': Z = 0.1

    - File naming convention:
      `bc2003_{res}_{model}_{metallicity}_{imf}_ssp.fits`
    - Units for `L_lambda` are Lsun / Angstrom / Msun.
    - Ages are taken from the same `TIME_SCALE.DAT` file as BC03_2003.

    See also
    --------
    :class:`SSPBase` : Common functionality for SSP models.

    References
    ----------
    Bruzual, G. & Charlot, S. (2003).
    Stellar population synthesis at the resolution of 2003.
    `MNRAS, 344(4), 1000–1028 <https://ui.adsabs.harvard.edu/abs/2003MNRAS.344.1000B/abstract>`_.

    `Gustavo Bruzual page <https://www.bruzual.org/>`_
    """
    _metallicity_map = {
     # Padova1994
    'm22': 0.0001,
    'm32': 0.0004,
    'm42': 0.004,
    'm52': 0.008,
    'm62': 0.02,
    'm72': 0.05,
    'm82': 0.1}
    _resolution = {'BaSeL': 'lr', 'stelib': 'hr'}
    
    def __init__(self, isochrone='Padova1994', model='BaSeL',
                 imf='Chabrier', path=None, verbose=True) -> None:
        self.isochrone = isochrone
        self.model, model_key = self._parse_model(model)
        self.imf, imf_key = self._parse_imf(imf)

        if path is None:
            self.path = os.path.join(self.default_path,
                                     'BC03', 'bc03_2013ver', "bc03",
                                     self.isochrone, self.imf)
        else:
            self.path = path

        if verbose:
            print(f"> Initialising BC03 model {self.model} (IMF={self.imf})")
        self.metallicities = np.array(list(self._metallicity_map.values())
                                      ) * units.dimensionless_unscaled
        self.ages = np.loadtxt(
            os.path.join(self.default_path, 'BC03', 'TIME_SCALE.DAT')
            ) * units.yr

        self.log_ages_yr = np.log10(self.ages / units.yr)

        load_wavelength = False
        for i, metallicity_key in enumerate(self._metallicity_map.keys()):
            fits_path = os.path.join(
                self.path, f"bc2003_{self._resolution[model_key]}_{model_key}_{metallicity_key}_{imf_key}_ssp.fits")
            table = Table.read(fits_path)
            if not load_wavelength:
                self.wavelength = table['wavelength'].value * u.angstrom
                self.wavelength = convert_wavelength_medium(
                    self.wavelength, "air", self.wavelength_medium)
                self.L_lambda = np.zeros((self.metallicities.size, self.ages.size,
                                          self.wavelength.size))  * u.Lsun / u.Angstrom / u.Msun
                load_wavelength = True
            table.remove_column("wavelength")
            for j, column in enumerate(table.itercols()):
                self.L_lambda[i, j] = column.value * self.L_lambda.unit

    def _parse_model(self, model):
        if 'basel' in model.lower():
            model = 'BaSeL'
            key = 'BaSeL'
        elif 'stelib' in model.lower():
            model = 'stelib'
            key = 'stelib'
        else:
            raise NameError(f"Unrecognized model: {model}.\n"
                             + "Select Basel or Stelib")
        return model, key

    def _parse_imf(self, imf):
        if 'cha' in imf.lower():
            imf = 'chabrier'
            key = 'chab'
        elif 'sal' in imf.lower():
            imf = 'salpeter'
            key = 'salp'
        elif 'kro' in imf.lower():
            imf = 'kroupa'
            key = 'kro'
        else:
            raise NameError(f"Unrecognized IMF: {imf}.\n"
                             + "Select Chabrier, Salpeter or Kroupa")
        return imf, key


class BC03_2016(SSPwithCloudyGasModel):
    """
    BC03 SSP models (Bruzual & Charlot 2003, 2016 updated version).

    This class implements the 2016 version of the Bruzual & Charlot (BC03)
    simple stellar population (SSP) models. It includes higher metallicity
    coverage and new stellar libraries, including MILES, STELIB, and BaSeL.
    Stellar tracks and isochrones are based on the PARSEC code (Bressan et al. 2012).
    This version uses updated file naming conventions and directory structure.

    Parameters
    ----------
    model : str, optional
        Stellar spectral library. Must be one of:

        - 'BaSeL'  : BaSeL 3.1 + ATLAS (low resolution)
        - 'STELIB' : STELIB + ATLAS (high resolution)
        - 'MILES'  : MILES + STELIB (high resolution)

        Case-insensitive. Default is 'BaSeL'.
    imf : str, optional
        Initial Mass Function. Must be one of:

        - 'chabrier' or 'cha' : Chabrier IMF
        - 'salpeter' or 'sal' : Salpeter IMF
        - 'kroupa' or 'kro'    : Kroupa IMF

        Case-insensitive. Default is 'Kroupa'.
    path : str or None, optional
        Filesystem path to the BC03 model data. If None (default), the package
        default path is used.
    load_properties : bool, optional
        If True (default), load the model properties during initialization. The
        properties include remnant mass fraction, returned mass fraction,
        supernova rate, and ionizing photon rates (Q_HI, Q_HeI, Q_HeII) as a function
        of age and metallicity (see :class:`SSPBase`).
    verbose : bool, optional
        If True (default), print informational messages during initialization.

    Example
    -------
    Create a BC03 SSP object using the Chabrier IMF and BaSeL library:

    >>> from pst.SSP import BC03_2016
    >>> ssp = BC03_2016(model='BaSeL', imf='Chabrier')
    >>> print(ssp.wavelength)
    <Quantity [ ... ] Angstrom>
    >>> sed = ssp.L_lambda[0, -1]  # SED for lowest metallicity and oldest age

    Notes
    -----
    - This version supports extended metallicity coverage up to Z = 0.1.
    - The directory and file naming conventions follow:

        bc2003_{res}_{model_key}_{metallicity}_{imf_key}_ssp.fits

    - Supported metallicities (Padova1994 isochrones):

        - 'm22': Z = 0.0001
        - 'm32': Z = 0.0004
        - 'm42': Z = 0.004
        - 'm52': Z = 0.008
        - 'm62': Z = 0.02
        - 'm72': Z = 0.05
        - 'm82': Z = 0.1

    - MILES input is selected via `model='MILES'` (resolved as `xmiless` internally).

    See also
    --------
    :class:`SSPBase` : Base class for all SSP models.

    References
    ----------
    Bruzual, G., & Charlot, S. (2003).
    Stellar population synthesis at the resolution of 2003.
    `MNRAS, 344(4), 1000-1028 <https://ui.adsabs.harvard.edu/abs/2003MNRAS.344.1000B/abstract>`_.

    `Gustavo Bruzual page <https://www.bruzual.org/>`_

    Gutkin, J., Charlot, S., & Bruzual, G. (2016).
    Modelling the nebular emission from primeval to present-day star-forming galaxies
    `MNRAS, 462(2), 1757-1774 <https://ui.adsabs.harvard.edu/abs/2016MNRAS.462.1757G>`_.
    """

    _metallicity_map = {
     # Padova1994
    'm22': 0.0001,
    'm32': 0.0004,
    'm42': 0.004,
    'm52': 0.008,
    'm62': 0.02,
    'm72': 0.05,
    'm82': 0.1}

    # Wavelength resolution corresponding to each atmospheric library
    _resolution = {'BaSeL': 'lr', 'stelib': 'hr', 'xmiless': 'hr'}
    isochrone = "PARSEC2012"

    def __init__(self, model='BaSeL', imf='Kroupa', path=None, load_properties=True,
                 gas_emission=False, log_u=-2.0, verbose=True) -> None:
        
        self.stellar_library, model_key = self._parse_model(model)
        self.imf, imf_key = self._parse_imf(imf)

        if path is None:
            self.path = os.path.join(self.default_path, 'BC03', 'bc03_2016ver',
                                     self.stellar_library, self.imf)
        else:
            self.path = path

        ages_file = os.path.join(self.default_path, 'BC03', 'TIME_SCALE.DAT')
        if not os.path.isfile(ages_file):
            raise FileNotFoundError(f"Required ages file not found: {ages_file}")

        if verbose:
            print(f"> Initialising BC03 model {self.stellar_library} (IMF={self.imf})")

        # Grid of metallicities and ages
        self.metallicities = np.array(list(self._metallicity_map.values())
                                      ) * units.dimensionless_unscaled
        self.ages = np.loadtxt(ages_file, skiprows=1) << units.yr

        # TODO: deprecate
        self.log_ages_yr = np.log10(self.ages / units.yr)

        # Load SEDs from files
        load_wavelength = False
        remnant_mass_frac = np.zeros((self.metallicities.size, self.ages.size))
        returned_mass_frac = np.zeros((self.metallicities.size, self.ages.size))
        snr = np.zeros((self.metallicities.size, self.ages.size)) / (units.yr * units.Msun)
        log_q_hi = np.zeros((self.metallicities.size, self.ages.size))
        log_q_hei = np.zeros((self.metallicities.size, self.ages.size))
        log_q_heii = np.zeros((self.metallicities.size, self.ages.size))

        for i, metallicity_key in enumerate(self._metallicity_map.keys()):
            fits_path = os.path.join(
                self.path, f"bc2003_{self._resolution[model_key]}_{model_key}_{metallicity_key}_{imf_key}_ssp.fits")

            if not os.path.isfile(fits_path):
                raise FileNotFoundError(f"Required FITS file not found: {fits_path}")

            table = Table.read(fits_path)
            if not load_wavelength:
                self.wavelength = table['wavelength'].value << u.angstrom
                self.wavelength = convert_wavelength_medium(
                    self.wavelength, "air", self.wavelength_medium)
                self.stellar_L_lambda = np.zeros((self.metallicities.size, self.ages.size,
                                          self.wavelength.size))  << u.Lsun / u.Angstrom / u.Msun
                load_wavelength = True
            table.remove_column("wavelength")
            for j, column in enumerate(table.itercols()):
                self.stellar_L_lambda[i, j] = column.value << self.stellar_L_lambda.unit
            
            if load_properties:
                # Load the mass return fractions and SNR from the properties file
                props_path = os.path.join(
                self.path, f"bc2003_{self._resolution[model_key]}_{model_key}_{metallicity_key}_{imf_key}_ssp.4color")
                if not os.path.isfile(props_path):
                    raise FileNotFoundError(f"Required properties file not found: {props_path}")
                
                props_table = Table.read(props_path, format='ascii',
                                         header_start=29)
                remnant_mass_frac[i] = props_table['M_remnants'].value
                returned_mass_frac[i] = props_table['M_ret_gas'].value

                # Load the SN rates
                props_path = os.path.join(
                self.path, f"bc2003_{self._resolution[model_key]}_{model_key}_{metallicity_key}_{imf_key}_ssp.3color")

                if not os.path.isfile(props_path):
                    raise FileNotFoundError(f"Required properties file not found: {props_path}")

                props_table = Table.read(props_path, format='ascii',
                                         header_start=29)
                
                log_q_hi[i] = props_table['NLy'].value
                log_q_hei[i] = props_table['NHeI'].value
                log_q_heii[i] = props_table['NHeII'].value

                bol_lum_lsun = props_table['Bol_Flux'].value
                bol_snr = props_table['SNR/yr/Lo'].value
                snr[i] = bol_snr * bol_lum_lsun << (1 / units.yr / units.Msun)

        self.remnant_mass_frac = remnant_mass_frac
        self.returned_mass_frac = returned_mass_frac
        self.log_ionising_HI_photons = log_q_hi
        self.log_ionising_HeI_photons = log_q_hei
        self.log_ionising_HeII_photons = log_q_heii
        self.supernova_rate = snr

        # Setup gas emission
        if gas_emission:
            if verbose:
                print("Setting up gas emission for BC03_2016...")
            self._setup_gas_emission(model_key, log_u=log_u)

    def _setup_gas_emission(self, model_key, log_u=-2.0):
        path = os.path.join(
            self.path,
            f"cloudy_{model_key.lower()}_{self.imf.lower()}.fits")
        
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required Cloudy gas emission file not found: {path}")

        with fits.open(path) as hdul:
            transmission = hdul["TRANS"].data
            self.gas_transmission_grid = transmission
            self.gas_L_lambda_grid = hdul["TOTAL"].data
            self.log_u_array = hdul["LOGU"].data
        self.log_u = log_u

    def _parse_model(self, model):
        if 'basel' in model.lower():
            model = 'BaSeL3.1_Atlas'
            key = 'BaSeL'
        elif 'stelib' in model.lower():
            model = 'Stelib_Atlas'
            key = 'stelib'
        elif 'miles' in model.lower():
            model = 'Miles_Atlas'
            key = 'xmiless'
        else:
            raise NameError(f"Unrecognized model: {model}.\n"
                             + "Select Basel, Stelib, Miles")
        return model, key

    def _parse_imf(self, imf):
        if 'cha' in imf.lower():
            imf = 'Chabrier_IMF'
            key = 'chab'
        elif 'sal' in imf.lower():
            imf = 'Salpeter_IMF'
            key = 'salp'
        elif 'kro' in imf.lower():
            imf = 'Kroupa_IMF'
            key = 'kroup'
        else:
            raise NameError(f"Unrecognized IMF: {imf}.\n"
                             + "Select Chabrier, Salpeter or Kroupa")
        return imf, key

class BaseGM(SSPBase):
    """
    SSP model class for the GM (Granada-MILES) base used in the CALIFA survey.

    This class loads a combined grid of simple stellar population (SSP) models:

    - The **young stellar populations** (ages < 63 Myr) are taken from GRANADA models developed by González Delgado et al. (2005).
    - The **older populations** (ages ≥ 63 Myr) are based on the MILES spectral
      library, specifically using the models from Vazdekis et al. (2010).

    Parameters
    ----------
    path : str or None, optional
        Path to the `gsd01_156.fits` file containing the GRANADA SSP model cube.
        If None, a default path is used. The companion `fits_like_properties.dat`
        file containing the age and metallicity grid must reside in the same directory.
    verbose : bool, optional
        If True, print initialization messages. Default is True.

    Notes
    -----
    - The Granada models are provided as 156 SEDs, reshaped to a (39 × 4) grid
      of ages and metallicities.
    - All models assume a **Salpeter (1955) initial mass function (IMF)**.
    - Spectral range: **3000 Å to 7000 Å**, with **0.3 Å resolution**.

    Example
    -------
    >>> from pst.SSP import BaseGM
    >>> gm = BaseGM(verbose=False)
    >>> print(gm.wavelength[0], gm.wavelength[-1])
    3000.0 Angstrom 7000.0 Angstrom
    >>> print(gm.ages.min(), gm.ages.max())
    1e6 yr 1.3e10 yr

    References
    ----------
    González Delgado, R. M., et al. (2005).
    "Evolutionary stellar population synthesis at high spectral resolution: optical wavelengths ." MNRAS, 357, 945.
    https://ui.adsabs.harvard.edu/abs/2005MNRAS.357..945G

    Sánchez, S. F., et al. (2012).
    "CALIFA, the Calar Alto Legacy Integral Field Area survey: I. Survey presentation."
    A&A, 538, A8. https://ui.adsabs.harvard.edu/abs/2012A%26A...538A...8S
    """
    def __init__(self, path=None, verbose=True):
        if path is None:
            self.path = os.path.join(self.default_path, 'BaseGM',
                                     'gsd01_156.fits')
            self._ssp_properties_path = os.path.join(
            self.default_path,
            'BaseGM', 'fits_like_properties.dat')
        else:
            self.path = path
            self._ssp_properties_path = os.path.join(os.path.dirname(path),
                                                    "fits_like_properties.dat")

        self.imf = "Salpeter"
        self.metallicities = np.loadtxt(self._ssp_properties_path, usecols=(1)
                                        ) * units.dimensionless_unscaled
        self.ages = np.loadtxt(self._ssp_properties_path, usecols=(0)) * units.yr
        self.log_ages_yr = np.log10(self.ages / units.yr)

        if verbose:
            print("> Initialising GRANADA models (IMF=Salpeter)")
        ssp_fits = fits.open(self.path)
        wl0 = ssp_fits[0].header['CRVAL1']
        deltawl = ssp_fits[0].header['CDELT1']

        self._header = ssp_fits[0].header
        self.norm = np.array(
            [ssp_fits[0].header['NORM'+str(i)] for i in range(156)]
            ) * units.Lsun / units.Msun / units.Angstrom

        SED = ssp_fits[0].data * self.norm[:, np.newaxis]
        SED = SED.reshape(39, 4, -1)
        self.norm = self.norm.reshape(39, 4)
        self.age_sort = np.argsort(self.ages.reshape(39, 4), axis=0)
        SED = SED[self.age_sort[:, 0], :, :]
        self.norm = self.norm[self.age_sort[:, 0], :]
        SED = SED.transpose(1, 0, 2)
        self.norm = self.norm.transpose(1, 0)
        self.wavelength = np.arange(wl0, wl0 + deltawl * SED.shape[-1],
                                    deltawl)  * units.Angstrom # AA
        self.wavelength = convert_wavelength_medium(
            self.wavelength, "air", self.wavelength_medium)
        self.L_lambda = SED
        ssp_fits.close()

        self.ages = np.unique(self.ages)
        self.log_ages_yr = np.log10(self.ages.value) * units.dimensionless_unscaled
        self.metallicities = np.sort(np.unique(self.metallicities))


# class FSPS(SSPBase):
#     """Fast Stellar Population Synthesis models..."""

#     def __init__(self):
#         print("> Initialising FSPS models")
#         self.path = os.path.join(config.path_to_ssp_models, 'FSPS',
#                                  'fsps_ssp_models.hdf5')
#         file = h5py.File(self.path, 'r')
#         elements = list(file.keys())
#         log_ages = []
#         metallicities = []
#         for elem_i in elements:
#             if elem_i.find('log_age') >= 0:
#                 init = 'log_age_'
#                 end = '_Z_'
#                 log_ages.append(elem_i[elem_i.find(init)+len(init):
#                                        elem_i.find(end)])
#                 metallicities.append(elem_i[elem_i.find(end)+len(end):])
#         metallicities = np.sort(np.unique(metallicities))
#         log_ages = np.unique(log_ages)
#         self.wavelength = file['wavelength'][()]
#         self.metallicities = np.array(metallicities, dtype=float)
#         self.log_ages_yr = np.sort(np.array(log_ages, dtype=float))
#         self.ages = 10**self.log_ages_yr

#         self.L_lambda = self.L_lambda = np.empty(
#             shape=(self.metallicities.size, self.log_ages_yr.size,
#                    self.wavelength.size), dtype=np.float32)
#         for i, met in enumerate(metallicities):
#             for j, log_age in enumerate(log_ages):
#                 name = 'log_age_{}_Z_{}'.format(log_age, met)
#                 l_lambda = file[name]['L_lambda'][()]
#                 self.L_lambda[i][j] = l_lambda
#         file.close()
#          = 'Lsun/Angstrom/Msun'


class XSL(SSPBase):
    """
    X-Shooter SSP empirical models.

    These models provide spectral energy distributions for simple stellar populations
    observed with the `X-Shooter instrument <http://www.eso.org/sci/facilities/paranal/instruments/xshooter/overview.html>`_. They cover a wide range of ages and
    metallicities, using two sets of isochrones and two IMFs.

    Parameters
    ----------
    IMF : str
        Initial Mass Function to use. Options:

        - 'Kroupa' : Kroupa (2001) IMF
        - 'Salpeter' : Salpeter (1955) IMF
    ISO : str
        Set of isochrones to use. Options:

        - 'P00' : Padova 2000 isochrones
        - 'PC' : PARSEC-COLIBRI isochrones
    path : str or None, optional
        Path to directory containing the SSP FITS files.
        If None, defaults to `default_path/XSL/IMF`.
    verbose : bool, optional
        If True, prints initialization messages. Default is True.

    Notes
    -----
    - Model files must be available in the specified `path`.

    References
    ----------
    Verro, K., Trager, S.C., Peletier, R.F., et al. 2022, `A&A, 661, A50 <https://ui.adsabs.harvard.edu/abs/2022A&A...661A..50V>`_.

    Project home page: http://xsl.u-strasbg.fr/index.html

    See also
    --------
    SSPBase
        Base class for SSP models.

    Example
    -------
    >>> from pst.SSP import XSL
    >>> xsl = XSL(IMF='Kroupa', ISO='P00', verbose=False)
    >>> print(xsl.wavelength[0], xsl.wavelength[-1])
    3000.0 Angstrom 25000.0 Angstrom
    >>> print(xsl.ages.min(), xsl.ages.max())
    5e7 yr 1.6e10 yr
    >>> print(xsl.metallicities)
    [0.0004 0.001 0.004 0.008 0.019 0.03]
    >>> print(xsl.L_lambda.shape)
    (6, 26, 58642)
    """
    _c_imf = dict(salpeter=9799552.50, kroupa=5567946.09)

    _initial_mass_functions = ["Kroupa", "Salpeter"]
    _iso_ages = {
            "PC": 10**np.arange(7.7, 10.1, 0.1) << u.yr,
            "P00": np.array([8.91e8, 1e9, 1.12e9, 1.26e9, 1.41e9, 1.58e9,
                             1.78e9, 2e9, 2.24e9, 2.51e9, 2.82e9, 3.16e9, 3.55e9,
                             3.98e9, 4.47e9, 5.01e9, 5.62e9, 6.31e9,
                             7.08e9, 7.94e9, 8.91e9, 1e10, 1.12e10, 1.26e10,
                             1.41e10, 1.59e10, 1.78e10]) << u.yr
            }
    _iso_metals = {
            "P00": np.array([0.0004, 0.001, 0.004, 0.008, 0.019, 0.03]
                           ) << u.dimensionless_unscaled,
            "PC": 10**np.array([-2.2, -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.8,
                             -0.6, -0.4, -0.2, 0, 0.2]) * 0.019 << u.dimensionless_unscaled
            }
    _n_wavelength = 58642

    def __init__(self, IMF, ISO, path=None, verbose=True):
        if verbose:
            print("> Initialising X-Shooter (XSL) models (IMF={}, ISO={})".format(
                IMF, ISO))
        if (IMF != 'Kroupa') & (IMF != 'Salpeter'):
            raise NameError('IMF not valid (use Kroupa | Salpeter)')
        self.imf = IMF
        if (ISO != 'P00') & (ISO != 'PC'):
            raise NameError('ISO not valid (use P00 for Padova2000 or PC for PARSEC/COLIBRI)')
        if path:
            self.path = path 
        else:
            self.path = os.path.join(self.default_path, 'XSL', IMF)

        self._get_ssps(ISO)
        self._fetch_files(ISO, IMF)
 
    def _get_ssps(self, iso):
        self.ages = self._iso_ages[iso]
        self.log_ages_yr = np.log10(self.ages.to_value("yr"))
        self.metallicities = self._iso_metals[iso]
        self.L_lambda = np.empty(
            shape=(self.metallicities.size, self.ages.size,
                   self._n_wavelength), dtype=np.float32
                   ) * units.Lsun / units.Msun / units.Angstrom
 
    def _fetch_files(self, iso, imf):
        c_solar = self._c_imf[imf.lower()]  # Convert to solar units
        if iso == "P00":
            file_fmt = r"XSL_SSP_T{:2.2e}_Z{}_Kroupa_P00.fits"
            for age_idx, age in enumerate(self.ages):
                for met_idx, met in enumerate(self.metallicities):
                    filename = file_fmt.format(age.to_value("yr"), met.value)
                    path_to_file = os.path.join(self.path, filename)
                    print(path_to_file)
                    if not os.path.isfile(path_to_file):
                        raise FileNotFoundError(f"{path_to_file} not found")
                    with fits.open(path_to_file) as hdul:
                        spec = hdul[0].data * c_solar
                        self.L_lambda[met_idx][age_idx] = spec * self._L_lambda.unit
        elif iso == "PC":
            file_fmt = r"XSL_SSP_logT{:.1f}_MH{:.1f}_Kroupa_PC.fits"
            for age_idx, age in enumerate(self.ages):
                for met_idx, met in enumerate(self.metallicities):
                    filename = file_fmt.format(np.log10(age.to_value("yr")),
                                               np.log10(met.value / 0.019))
                    if met == 0.019:
                        filename = file_fmt.format(np.log10(age.to_value("yr")),
                                               np.log10(met.value / 0.019 - 1e-3))
                    path_to_file = os.path.join(self.path, filename)
                    print(path_to_file)
                    if not os.path.isfile(path_to_file):
                        raise FileNotFoundError(f"{path_to_file} not found")
                    with fits.open(path_to_file) as hdul:
                        spec = hdul[0].data * c_solar
                        self.L_lambda[met_idx][age_idx] = spec * self._L_lambda.unit

        # Use the last file to load the wavelenth array
        with fits.open(path_to_file) as hdul:
            self.wavelength = 10**(
                (np.arange(0, hdul[0].data.size, 1) - hdul[0].header['CRPIX1'])
                * hdul[0].header['CDELT1'] + hdul[0].header['CRVAL1'] + 1
                ) * units.Angstrom
            self.wavelength = convert_wavelength_medium(
                self.wavelength, "air", self.wavelength_medium)

class EMILES(SSPBase):
    """
    E-MILES simple stellar population (SSP) models.

    These models provide high-quality empirical SSP spectra covering the
    spectral range 1680−50000 Å at moderately high resolution. The E-MILES
    library combines multiple stellar libraries and theoretical isochrones
    to deliver spectra of single-age, single-metallicity populations.

    The UV spectral range (1680–3540 Å) is computed using the `NGSL space-based
    stellar library <https://archive.stsci.edu/prepds/stisngsl/>`_, offering a significant improvement over earlier space-based
    models. The optical spectra use the MILES empirical library, and redder
    wavelengths are covered by `Indo-US <https://noirlab.edu/science/observing-noirlab/observing-kitt-peak/telescope-and-instrument-documentation/cflib>`_, `CaT <https://research.iac.es/proyecto/miles/pages/stellar-libraries/cat-library.php>`_, and `IRTF <https://irtfweb.ifa.hawaii.edu/~spex/IRTF_Spectral_Library/>`_ empirical libraries,
    all computed with consistent methods.

    The SSP spectra span metallicities from −1.79 < [M/H] < +0.26 and ages
    greater than 30 Myr, across several IMF types with varying slopes.

    Spectral resolution:

        - UV range (λ < 3060 Å): FWHM ≈ 3 Å
        - UV range (3060 Å < λ < 3540 Å): FWHM ≈ 5 Å
        - Optical range (3540 Å to 8950 Å): FWHM ≈ 2.5 Å
        - Infrared (longer wavelengths): σ = 60 km/s

    Parameters
    ----------
    iso : str
        Isochrone set to use. Options:

        - 'BASTI' : BASTI isochrones (Pietrinferni et al. 2004)
        - 'PADOVA00' : Padova 2000 isochrones (Girardi et al. 2000)
    imf : str
        Initial mass function to use. Options:

        - 'KROUPA_UNIVERSAL' : Kroupa universal IMF (Kroupa 2001)
        - 'UNIMODAL' : Unimodal IMF (single power-law, Vazdekis et al. 1996)
        - 'BIMODAL' : Bimodal IMF (Vazdekis et al. 1996)
        - 'CHABRIER' : Chabrier IMF (Chabrier 2003)
    path : str or None, optional
        Path to the directory containing the E-MILES FITS files.
        Defaults to `default_path/EMILES`.
    verbose : bool, optional
        If True, prints initialization messages. Default is True.

    Notes
    -----
    - The spectral resolution and wavelength coverage follow Vazdekis et al. (2016)
      and Röck et al. (2016).
    - The models cover a wavelength range of approximately 1680–50000 Å with
      spectral resolution ~2.5 Å (FWHM).
    - The metallicities are given as logarithmic values relative to solar,
      with solar metallicity fixed at Z=0.019.

    References
    ----------
    Vazdekis, A., Koleva, M., Ricciardelli, E., et al. 2016, `MNRAS, 463, 3409 <https://ui.adsabs.harvard.edu/abs/2016MNRAS.463.3409V/abstract>`_
    Röck, B., Vazdekis, A., Ricciardelli, E., et al. 2016, `A&A, 589, A73, 8 <https://ui.adsabs.harvard.edu/abs/2016A%26A...589A..73R/abstract>`_

    See also
    --------
    SSPBase
        Base class for simple stellar population models.

    Example
    -------
    >>> from pst.SSP import EMILES
    >>> emiles = EMILES(iso='BASTI', imf='KROUPA_UNIVERSAL', verbose=False)
    >>> print(emiles.wavelength[0], emiles.wavelength[-1])
    1680.0 Angstrom 50000.0 Angstrom
    >>> print(emiles.ages.min(), emiles.ages.max())
    30.0 Myr 14.0 Gyr
    >>> print(emiles.metallicities)
    [0.0001 0.00016 ... 0.03]  # actual values depend on the isochrone
    >>> print(emiles.L_lambda.shape)
    (12, 52, 53689)
    """
    _lib_isochrones = {"BASTI": "iTp",
                  "PADOVA00": "iPp"}
    _lib_imfs = {"KROUPA_UNIVERSAL": "ku1.30",
                "UNIMODAL": "un",
                "BIMODAL": "bi",
                "CHABRIER": "ch1.30"}

    
    _n_wavelength = 53689  # Spectra size

    _iso_logmetals = {
        "BASTI": np.array([-2.27, -1.79, -1.49, -1.26, -0.96, -0.66, -0.35,
                           -0.25, 0.06, 0.15, 0.26, 0.4]),
        "PADOVA00": np.array([-2.32, -1.71 , -1.31 , -0.71, -0.40, 0.00, 0.22])
    }
    _iso_ages = {
        "BASTI": np.array(
            [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.15, 0.20, 0.25,
            0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.250,
            1.500, 1.750, 2.000, 2.25, 2.50, 2.75, 3.0, 3.25, 3.50, 3.75, 4.0,
            4.5, 5.0, 5.5, 6.0, 6.5, 7., 7.5, 8., 8.5, 9.0, 9.5, 10., 10.5, 11.,
            11.5, 12., 12.5, 13., 13.5, 14.]) << u.Gyr,
        "PADOVA00": np.array(
        [0.0631, 0.0708, 0.0794, 0.0891, 0.1000, 0.1122, 0.1259, 0.1413, 0.1585,
            0.1778, 0.1995, 0.2239, 0.2512, 0.2818, 0.3162, 0.3548, 0.3981, 0.4467,
            0.5012, 0.5623, 0.6310, 0.7079, 0.7943, 0.8913, 1.0000, 1.1220, 1.2589,
            1.4125, 1.5849, 1.7783, 1.9953, 2.2387, 2.5119, 2.8184, 3.1623, 3.5481,
            3.9811, 4.4668, 5.0119, 5.6234, 6.3096, 7.0795, 7.9433, 8.9125, 10.0000,
            11.2202, 12.5893, 14.1254, 15.8489, 17.7828]) << u.Gyr    
    }

    def __init__(self, iso, imf, path=None, verbose=True):
        if verbose:
            print("> Initialising E-MILES models (IMF={}, ISO={})".format(
                imf, iso))
        if path:
            self.path = path
        else:
            self.path = os.path.join(self.default_path, 'EMILES')
        model_name = self._get_models_prefix(iso, imf)
        self.imf = imf
        self._load_models(model_name)

    def _get_models_prefix(self, iso, imf):
        """Get the file prefix used to load the model files."""
        model_name = os.path.join(self.path, "E")
        # IMF
        if not imf.upper() in self._lib_imfs.keys():
            raise NameError(f"Input IMF {imf} not recognized"
                            + f"\nThe available isochrones are: {self._lib_imfs.keys()}")
        else:
            model_name += self._lib_imfs[imf.upper()]
        # Metallicity and age
        model_name += r"Z{}{:.2f}T{:07.4f}_"

        # Isochrone
        if not iso.upper() in self._lib_isochrones:
            raise NameError(f"Input isochrone {iso} not recognized"
                            + f"\nThe available isochrones are: {list(self._lib_isochrones.keys())}")
        else:
            model_name += self._lib_isochrones[iso.upper()]
            self._ages = self._iso_ages[iso.upper()]
            self.log_ages_yr = np.log10(self._ages / units.yr)
            # Solar metallicity defined in V+16.
            self._logmetals = self._iso_logmetals[iso.upper()]
            self._metallicities = 10**self._logmetals * 0.019
        # Alpha over iron
        model_name += "0.00_baseFe.fits"
        return model_name

    def _load_models(self, model_name):
        """Load the SSP models from individual FITS files."""
        self.L_lambda = np.zeros(
            (self.metallicities.size, self.ages.size,
             self._n_wavelength))  * u.Lsun / u.Angstrom / u.Msun

        for met_idx, metal in enumerate(self._logmetals):
            if metal < 0:
                m_prefix = "m"
            else:
                m_prefix = "p"

            for age_idx, age in enumerate(self.ages.to_value("Gyr")):
                file = model_name.format(m_prefix, np.abs(metal), age)
                assert os.path.isfile(file), f"File {file} not found"
                with fits.open(file) as hdul:
                    self.L_lambda[met_idx, age_idx] = hdul[0].data << self.L_lambda.unit
        
        with fits.open(file) as hdul:
            wcs = WCS(hdul[0].header)
            self.wavelength = wcs.array_index_to_world_values(
                np.arange(0, self._n_wavelength)) << u.AA
            self.wavelength = convert_wavelength_medium(
                self.wavelength, "air", self.wavelength_medium)


class BPASS(SSPBase):
    """
    BPASS v2.3 SSP models (Binary Population and Spectral Synthesis).

    This class uses the BPASS v2.3 data release (Byrne & Stanway 2023), which
    provides SSP spectral energy distributions computed with six alternative
    stellar atmosphere libraries and two values of [alpha/Fe], for populations
    that include interacting binary stars or only single stars.

    See ``ssp_installation/bpass/convert_bpass_to_fits.py`` for instructions on
    how to convert the original format into the one used by PST.

    Parameters
    ----------
    stellar_library : str, optional
        Stellar atmosphere library (case-insensitive). One of 'AP', 'BASEL',
        'C3K', 'CKC', 'Coelho' or 'sMILES'. Default is 'C3K'.
    alpha_fe : float, list of float or None, optional
        [alpha/Fe] values to load. BPASS v2.3 provides 0.0 and +0.4, although
        not every library covers both (BASEL and CKC only provide 0.0). If
        None (default), every value available for the library is loaded into
        the [alpha/Fe] axis of the grid.
    binary : bool, optional
        If True (default), use the populations including binary evolution.
        Otherwise, use the single-star populations (not recommended by the
        BPASS team).
    imf : str, optional
        BPASS initial mass function. The v2.3 release only provides 'imf135_300' (default):
        a broken power law with slopes -1.30 (0.1-0.5 Msun) and -2.35
        (0.5-300 Msun).
    path : str or None, optional
        Directory containing the PST BPASS FITS files. If None (default), the
        package default path plus 'BPASS' subdirectory is used.
    load_properties : bool, optional
        If True, load the mass fractions, supernova rates and
        ionising photon rates.
    verbose : bool, optional
        If True (default), print informational messages during initialization.

    Example
    -------
    >>> from pst.SSP import BPASS
    >>> ssp = BPASS(stellar_library='C3K')
    >>> print(ssp.alpha_fe, ssp.metallicities)
    >>> sed = ssp.L_lambda[1, -1, 30]  # [alpha/Fe]=+0.4, highest Z, log(age/yr) = 9

    Notes
    -----
    - ``L_lambda`` has shape ``(n_alpha_fe, n_metallicities, n_ages,
      n_wavelengths)``. The metallicity grid is the union of the metallicities
      available at each [alpha/Fe]; nodes without a BPASS model are flagged in
      ``available_models``, have zero SED and properties (log Q = -inf), and
      never receive mass in :meth:`get_weights`.
    - The SEDs are given in Lsun / Angstrom per Msun **formed**. BPASS uses
      Lsun = 3.848e33 erg/s; the converter rescales the luminosities to the
      astropy (IAU 2015) value, 3.828e33 erg/s.
    - Ages range from 10^6 to 10^11 yr in steps of 0.1 dex (51 ages). The last
      BPASS age (10^11 yr) shows an unphysical drop of the surviving stellar
      mass.
    - Metallicities (mass fractions) range from 1e-5 to 0.04 (Zsun = 0.02);
      the available values depend on the library and [alpha/Fe].
    - The native sampling is 1 Angstrom from 1 Angstrom to 10 micron, but the
      effective spectral resolution depends on the stellar library. The native
      wavelengths are in vacuum for the BASEL, C3K and CKC libraries and in air
      for the others; they are converted to ``wavelength_medium`` when loaded.
    - The models do not include nebular emission.
    - BPASS only tabulates the mass of surviving stars, not that of the
      stellar remnants. Hence ``returned_mass_frac`` is computed as
      ``1 - surviving stellar mass`` and ``remnant_mass_frac`` is zero, so
      ``current_mass`` corresponds to the mass in (non-remnant) stars.
    - ``supernova_rate`` includes all supernova types (core-collapse and
      Type Ia). The rate of each type is available in
      ``supernova_rate_by_type``.
    - Ionising photon rates are computed by integrating the native SEDs.

    References
    ----------
    Eldridge, J. J., Stanway, E. R., et al. (2017). Binary Population and Spectral Synthesis Version 2.1: Construction, Observational Verification, and New Results. `PASA, 34, e058 <https://ui.adsabs.harvard.edu/abs/2017PASA...34...58E>`_.

    Stanway, E. R. & Eldridge, J. J. (2018). Re-evaluating old stellar populations. `MNRAS, 479, 75 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.479...75S>`_.

    Byrne, C. M. & Stanway, E. R. (2023). BPASS v2.3 release with alternative stellar atmosphere libraries.

    `BPASS website <https://bpass.auckland.ac.nz>`_
    """
    version = "2.3"
    _stellar_libraries = {"ap": "AP", "basel": "BASEL", "c3k": "C3K",
                          "ckc": "CKC", "coelho": "Coelho", "smiles": "sMILES"}
    _imfs = ("imf135_300",)
    # Libraries whose native wavelengths are in vacuum (BASEL: assumed, too
    # low resolution to check from the line positions); the rest are in air.
    _vacuum_libraries = ("BASEL", "C3K", "CKC")
    _sn_types = ("IIP", "IIOTHER", "IB", "IC", "LGRB", "PISN", "LOWMASS", "IA")

    def __init__(self, stellar_library="C3K", alpha_fe=None, binary=True,
                 imf="imf135_300", path=None, load_properties=False,
                 verbose=True):
        self.stellar_library = self._parse_library(stellar_library)
        if imf not in self._imfs:
            raise NameError(f"Unrecognized IMF: {imf}. "
                            f"Available IMFs: {self._imfs}")
        self.imf = imf
        self.binary = bool(binary)
        population = "bin" if self.binary else "sin"
        self.isochrone = (f"BPASS v{self.version} "
                          + ("binary" if self.binary else "single-star")
                          + " evolution models")

        if path is None:
            self.path = os.path.join(self.default_path, "BPASS")
        else:
            self.path = path
        filename = os.path.join(
            self.path, f"bpass_v{self.version}_{population}_{self.imf}_"
            f"{self.stellar_library}.fits")
        if not os.path.isfile(filename):
            raise FileNotFoundError(
                f"BPASS file not found: {filename}\nConvert the native BPASS "
                "data with ssp_installation/bpass/convert_bpass_to_fits.py")

        with fits.open(filename) as hdul:
            selected = self._select_alpha(hdul, alpha_fe)
            alpha_values = [value for value, _ in selected]
            if verbose:
                print(f"> Initialising BPASS v{self.version} models "
                      f"({population}, {self.stellar_library}, IMF={self.imf}, "
                      "[alpha/Fe]=" + ", ".join(f"{a:+.1f}" for a in alpha_values)
                      + ")")
            self.wavelength = np.array(hdul["WAVE"].data, dtype=float
                                       ) << u.Angstrom
            native = ("vacuum" if self.stellar_library in self._vacuum_libraries
                      else "air")
            self.wavelength = convert_wavelength_medium(
                self.wavelength, native, self.wavelength_medium)
            self.log_ages_yr = np.array(hdul["LOGAGE"].data, dtype=float)
            self.ages = 10**self.log_ages_yr << u.yr

            # Common metallicity grid: union over the selected [alpha/Fe]
            props = [hdul[f"PROP_{tag}"].data for _, tag in selected]
            z_per_alpha = [np.array(p["Z"], dtype=float) for p in props]
            grid_z = np.unique(np.concatenate(z_per_alpha))
            z_rows = [np.searchsorted(grid_z, z) for z in z_per_alpha]
            available = np.zeros((len(selected), grid_z.size), dtype=bool)
            for a, rows in enumerate(z_rows):
                available[a, rows] = True

            self.alpha_fe = alpha_values
            self.metallicities = grid_z << u.dimensionless_unscaled
            self.available_models = available

            grid_shape = (len(selected), grid_z.size, self.ages.size)
            sed = np.zeros(grid_shape + (self.wavelength.size,),
                           dtype=np.float32)
            for a, (_, tag) in enumerate(selected):
                sed[a, z_rows[a]] = hdul[f"SED_{tag}"].data
            self.L_lambda = sed << u.Lsun / u.Angstrom / u.Msun

            if load_properties:
                def gather(column, fill=0.0):
                    """(n_alpha_fe, n_metallicities, n_ages) property grid."""
                    grid = np.full(grid_shape, fill, dtype=float)
                    for a, rows in enumerate(z_rows):
                        grid[a, rows] = props[a][column]
                    return grid

                # Missing models: no mass returned, no SNe, no ionising photons
                self.returned_mass_frac = 1.0 - gather("STELLAR_MASS_FRAC",
                                                       fill=1.0)
                dex_unit = u.dex(u.s**-1 / u.Msun)
                self.log_ionising_HI_photons = gather(
                    "LOG_Q_HI", -np.inf) << dex_unit
                self.log_ionising_HeI_photons = gather(
                    "LOG_Q_HEI", -np.inf) << dex_unit
                self.log_ionising_HeII_photons = gather(
                    "LOG_Q_HEII", -np.inf) << dex_unit
                sn_rates = {sn_type: gather(f"SNR_{sn_type}")
                            for sn_type in self._sn_types}
                self.supernova_rate_by_type = {
                    sn_type: rate << 1 / (u.yr * u.Msun)
                    for sn_type, rate in sn_rates.items()}
                self.supernova_rate = np.sum(list(sn_rates.values()), axis=0
                                             ) << 1 / (u.yr * u.Msun)

        self.name = (f"BPASS_v{self.version}_{population}_{self.imf}_"
                     f"{self.stellar_library}_afe"
                     + "_".join(f"{a:+.1f}" for a in alpha_values))

    def _parse_library(self, library):
        key = library.lower()
        if key not in self._stellar_libraries:
            raise NameError(
                f"Unrecognized stellar library: {library}.\nSelect one of "
                f"{list(self._stellar_libraries.values())}")
        return self._stellar_libraries[key]

    @staticmethod
    def _select_alpha(hdul, alpha_fe=None):
        """Return ``(alpha_fe, tag)`` pairs of the requested [alpha/Fe] values.

        ``alpha_fe`` is None (all available values), a number or a sequence.
        The pairs are sorted by increasing [alpha/Fe].
        """
        available = {}
        for hdu in hdul:
            if hdu.name.startswith("SED_"):
                available[float(hdu.header["ALPHAFE"])] = hdu.name[4:]
        if alpha_fe is None:
            return sorted(available.items())
        selected = {}
        for requested in np.atleast_1d(_alpha_fe_values(alpha_fe)):
            matches = [value for value in available
                       if np.isclose(value, requested, atol=1e-3)]
            if not matches:
                raise ValueError(
                    f"[alpha/Fe] = {requested} not available for this model. "
                    f"Available values: {sorted(available)}")
            selected[matches[0]] = available[matches[0]]
        return sorted(selected.items())


class FSPS(SSPBase):
    """FSPS single-stellar-population grids in the PST FITS format.

    By default, load the metallicity-dependent hot-star grid produced by
    ``make_fsps_grid.py`` (Conroy & Gunn 2010 for fbhb(Z), and Peacock et al.
    2017 for constant sbss=0.2). Alternatively, pass a numerical ``fbhb`` to
    load a legacy grid with a fixed blue-horizontal-branch fraction.

    Parameters
    ----------
    fbhb : float or None, optional
        If None (default), load ``*_hotstars_default.fits`` containing
        metallicity-dependent ``fbhb`` and ``sbss``. If a number in [0, 1],
        load the corresponding ``*_fbhb{fbhb:.2f}.fits`` fixed-fbhb grid.
        The string ``'default'`` is accepted as an alias for None.
    isochrone : str, optional
        Isochrone library (default 'MIST').
    stellar_library : str, optional
        Stellar spectral library (default 'C3K_HR').
    imf : {'salpeter', 'chabrier', 'kroupa'}, optional
        Initial mass function (default 'kroupa').
    path : str or None, optional
        Location of the PST FSPS FITS files. If None, use the 'FSPS'
        subdirectory of the package default SSP path.
    load_properties : bool, optional
        Also load stellar/remnant mass fractions, bolometric luminosities,
        and ionising photon rates (default True).
    verbose : bool, optional
        Print the model loaded (default True).

    Attributes
    ----------
    hot_stars_mode : {'default', 'fixed'}
        Hot-star prescription used to generate the grid.
    fbhb : float or None
        Scalar fixed blue-HB fraction; None for the default varying grid.
    fbhb_grid, sbss_grid : ndarray
        The actual values of both FSPS parameters at each metallicity,
        aligned with ``metallicities``.
    sbss : float or None
        Scalar specific BSS frequency if identical at all metallicities;
        otherwise None.
    fsps_parameters : dict
        FSPS settings recorded at grid-generation time.

    Examples
    --------
    >>> ssp = FSPS()              # Default metallicity-dependent prescription
    >>> ssp.fbhb_grid              # fbhb(Z), one value per native Z
    >>> ssp.sbss_grid              # sbss(Z), normally 0.2
    >>> old_grid = FSPS(fbhb=0.25)  # Legacy fixed prescription

    Notes
    -----
    - Spectral cube: (metallicity, age, wavelength), IAU Lsun / Angstrom
      per Msun initially formed. Wavelengths are in vacuum in the FITS file.
    - The standard high-resolution grids store 3000--10000 Angstrom only;
      the precomputed ionising photon rates use the *full* FSPS spectrum.
      Do not recompute the rates from the wavelength-cut SED.
    - ``fbhb=0`` preserves the native MIST/BaSTI horizontal branch, whereas
      nonzero ``fbhb`` replaces the default HB morphology in FSPS. The
      small-positive-fbhb limit is therefore discontinuous.
    - FSPS applies the extra hot HB/BSS components only at old ages
      (typically log10(age/yr) >= 9.5 in the generating FSPS version).
    - The spectra do not contain nebular emission or dust attenuation;
      supernova rates are not provided.

    References
    ----------
    Conroy, Gunn & White (2009), ApJ, 699, 486.
    Conroy & Gunn (2010), ApJ, 712, 833.
    Peacock et al. (2017), MNRAS, 470, 2652.
    """

    _imfs = ("salpeter", "chabrier", "kroupa")

    def __init__(self, fbhb=None, isochrone="MIST", stellar_library="C3K_HR",
                 imf="kroupa", path=None, load_properties=True, verbose=True):
        if imf.lower() not in self._imfs:
            raise NameError(f"Unrecognized IMF: {imf}. "
                            f"Available IMFs: {self._imfs}")

        self.imf = imf.lower()
        self.isochrone = isochrone.upper()
        self.stellar_library = stellar_library.upper()

        if fbhb is None or (isinstance(fbhb, str)
                            and fbhb.lower() == "default"):
            self.fbhb = None
            self.hot_stars_mode = "default"
        else:
            try:
                self.fbhb = float(fbhb)
            except (TypeError, ValueError) as exc:
                raise ValueError("fbhb must be a number in [0, 1], None, "
                                 "or 'default'") from exc
            if not np.isfinite(self.fbhb) or not 0 <= self.fbhb <= 1:
                raise ValueError(f"fbhb must be in [0, 1]; got {fbhb!r}")
            self.hot_stars_mode = "fixed"

        self.path = (os.path.join(self.default_path, "FSPS") if path is None
                     else os.fspath(path))
        self.filename = os.path.join(
            self.path,
            self._filename(self.isochrone, self.stellar_library,
                           self.imf, self.fbhb),
        )
        if not os.path.isfile(self.filename):
            available = self.list_models(self.path)
            raise FileNotFoundError(
                f"FSPS file not found: {self.filename}\n"
                f"Available files in {self.path}: {available}\n"
                "Generate the default grid using make_fsps_grid.py "
                "(without --hot-stars fixed), or select an existing "
                "numerical fbhb value."
            )

        if verbose:
            description = ("metallicity-dependent hot stars"
                           if self.fbhb is None
                           else f"fixed fbhb={self.fbhb:g}")
            print(f"> Initialising FSPS models ({self.isochrone}, "
                  f"{self.stellar_library}, IMF={self.imf}, {description})")

        with fits.open(self.filename) as hdul:
            header = hdul[0].header
            self.solar_metallicity = header.get("ZSOL")
            stored_mode = str(header.get("HOTMODE", "fixed")).lower()
            if stored_mode != self.hot_stars_mode:
                raise ValueError(
                    f"{self.filename}: header HOTMODE={stored_mode!r}, but "
                    f"requested {self.hot_stars_mode!r} prescription")

            wavelength = np.array(hdul["WAVE"].data, dtype=float) << u.Angstrom
            self.wavelength = convert_wavelength_medium(
                wavelength, header.get("WAVEMED", "vacuum"),
                self.wavelength_medium)
            self.log_ages_yr = np.array(hdul["LOGAGE"].data, dtype=float)
            self.ages = 10**self.log_ages_yr << u.yr
            props = hdul["PROP"].data
            z = np.array(props["Z"], dtype=float)
            self.metallicities = z << u.dimensionless_unscaled
            self.L_lambda = (np.array(hdul["SED"].data, dtype=np.float32)
                             << u.Lsun / u.Angstrom / u.Msun)

            # HOTSTARS records the actual fbhb/sbss applied at each metallicity.
            # New fixed files also contain it; older fixed files do not.
            if "HOTSTARS" in hdul:
                hot = hdul["HOTSTARS"].data
                hot_z = np.array(hot["Z"], dtype=float)
                if hot_z.shape != z.shape or not np.allclose(
                        hot_z, z, rtol=1e-10, atol=0):
                    raise ValueError("HOTSTARS.Z does not match PROP.Z")
                self.fbhb_grid = np.array(hot["FBHB"], dtype=float)
                self.sbss_grid = np.array(hot["SBSS"], dtype=float)
                self.logzsol_grid = np.array(hot["LOGZSOL"], dtype=float)
            elif self.hot_stars_mode == "fixed":
                # Backward compatibility with files generated by the old script.
                self.fbhb_grid = np.full(z.size, float(header.get(
                    "FBHB", self.fbhb)))
                self.sbss_grid = np.full(z.size, float(header.get("SBSS", 0.0)))
                self.logzsol_grid = (np.log10(z / self.solar_metallicity)
                                     if self.solar_metallicity is not None
                                     and self.solar_metallicity > 0 else None)
            else:
                raise ValueError(
                    f"{self.filename}: a default grid must contain the "
                    "HOTSTARS extension")

            if (not np.all(np.isfinite(self.fbhb_grid))
                    or not np.all(np.isfinite(self.sbss_grid))
                    or np.any((self.fbhb_grid < 0) | (self.fbhb_grid > 1))
                    or np.any(self.sbss_grid < 0)):
                raise ValueError("Invalid FBHB/SBSS values in the SSP grid")
            if self.hot_stars_mode == "fixed" and not np.allclose(
                    self.fbhb_grid, self.fbhb, atol=1e-8, rtol=0):
                raise ValueError("Stored FBHB values differ from requested fbhb")
            self.sbss = (float(self.sbss_grid[0])
                         if np.allclose(self.sbss_grid, self.sbss_grid[0])
                         else None)

            if "FSPSPAR" in hdul:
                parameters = hdul["FSPSPAR"].data

                def as_text(value):
                    return (value.decode().strip() if isinstance(value, bytes)
                            else str(value).strip())

                self.fsps_parameters = {
                    as_text(name): as_text(value) for name, value in
                    zip(parameters["NAME"], parameters["VALUE"])}
            else:
                self.fsps_parameters = {}

            if load_properties:
                def column(name):
                    """Return a (n_metallicities, n_ages) property array."""
                    return np.array(props[name], dtype=float)

                self.returned_mass_frac = 1.0 - column("STELLAR_MASS_FRAC")
                self.remnant_mass_frac = column("REMNANT_MASS_FRAC")
                self.log_bolometric_luminosity = column("LOG_LBOL") << u.dex(
                    u.Lsun / u.Msun)
                dex_unit = u.dex(u.s**-1 / u.Msun)
                self.log_ionising_HI_photons = column("LOG_Q_HI") << dex_unit
                self.log_ionising_HeI_photons = column("LOG_Q_HEI") << dex_unit
                self.log_ionising_HeII_photons = column("LOG_Q_HEII") << dex_unit

        suffix = ("hotstars_default" if self.fbhb is None
                  else f"fbhb{self.fbhb:.2f}")
        self.name = (f"FSPS_{self.isochrone}_{self.stellar_library}_"
                     f"{self.imf}_{suffix}")

    @staticmethod
    def _filename(isochrone, stellar_library, imf, fbhb=None):
        prefix = (f"fsps_{isochrone.lower()}_{stellar_library.lower()}_"
                  f"{imf.lower()}")
        return (f"{prefix}_hotstars_default.fits" if fbhb is None
                else f"{prefix}_fbhb{fbhb:.2f}.fits")

    @classmethod
    def list_models(cls, path=None):
        """Return sorted FSPS filenames, including default and fixed grids."""
        if path is None:
            path = os.path.join(cls.default_path, "FSPS")
        return sorted(os.path.basename(filename)
                      for filename in glob(os.path.join(path, "fsps_*.fits")))

if __name__ == '__main__':
    # ssp = PopStar(IMF='cha_0.15_100')
    from matplotlib import pyplot as plt
    ssp = BaseGM()

# %%                                                    ... Paranoy@ Rulz! ;^D
# Mr Krtxo \(ﾟ▽ﾟ)/
