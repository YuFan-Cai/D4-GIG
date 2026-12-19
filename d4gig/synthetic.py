"""Shared samplers for homogeneous, textured and shoreline backscatter fields."""
import math

import numpy as np


HOMOGENEOUS_FRACTION = .15
STRUCTURED_FRACTION = .35 / (1. - HOMOGENEOUS_FRACTION)
MEAN_MIN, MEAN_MAX = .01, 1.
CV_MIN, CV_MAX = .3, .9
IID_FAMILIES = ("GIG", "Gamma", "InvGamma")
STRUCTURED_DEFAULTS = dict(
    shore_probability=2. / 3.,
    water_fraction=(.25, .75),
    shore_contrast=(1.5, 5.),
    water_cv=(.15, .30),
    land_cv=(.30, .70),
    land_contrast=(1.5, 4.),
)


def family_probabilities():
    return {
        "GIG": .5 / 3.,
        "Gamma": .5 / 3.,
        "InvGamma": .5 / 3.,
        "shore": .35 * STRUCTURED_DEFAULTS["shore_probability"],
        "land_texture": .35 * (1. - STRUCTURED_DEFAULTS["shore_probability"]),
        "homogeneous": HOMOGENEOUS_FRACTION,
    }


def _latent_field(generator, family, mean, cv, size):
    """Internal exact NumPy samplers; no label or parameters are exported."""
    if family == "homogeneous":
        return np.full(size, mean, dtype=np.float64)
    concentration = 1. / (cv * cv)
    if family == "GIG":
        # GIG(-1/2, b=kappa*mu, c=kappa/mu): E[X]=mu, CV^2=1/kappa.
        return generator.wald(mean, concentration * mean, size=size)
    if family == "Gamma":
        return generator.gamma(concentration, mean / concentration, size=size)
    if family == "InvGamma":
        shape = 2. + concentration
        beta = mean * (shape - 1.)
        return beta / generator.gamma(shape, 1., size=size)
    raise ValueError("Unknown synthetic latent family: %r" % family)


def _land_trend(generator, x, y, contrast):
    """Two broad, nonperiodic features with a bounded mean-intensity contrast."""
    field = np.zeros(np.broadcast(x, y).shape, dtype=np.float64)
    for amplitude in (1., -1.):
        cx, cy = generator.uniform(-.35, .35, size=2)
        wx, wy = generator.uniform(.12, .45, size=2)
        angle = generator.uniform(0., 2. * math.pi)
        u = math.cos(angle) * (x - cx) + math.sin(angle) * (y - cy)
        v = -math.sin(angle) * (x - cx) + math.cos(angle) * (y - cy)
        field += amplitude * np.exp(-.5 * ((u / wx)**2 + (v / wy)**2))
    low, high = field.min(), field.max()
    if high == low:
        return np.ones_like(field)
    return np.exp(math.log(contrast) * (field - low) / (high - low))


def _structured_field(generator, mean, size):
    """Draw independent GIG latent values conditional on spatial parameter maps."""
    settings = STRUCTURED_DEFAULTS
    height, width = size
    y = np.linspace(-.5, .5, height)[:, None]
    x = np.linspace(-.5, .5, width)[None, :]
    is_shore = generator.random() < settings['shore_probability']
    if is_shore:
        if height * width < 2:
            raise ValueError("A synthetic shoreline requires at least two pixels")
        angle = generator.uniform(0., 2. * math.pi)
        along = math.cos(angle) * x + math.sin(angle) * y
        across = -math.sin(angle) * x + math.cos(angle) * y
        curvature = generator.uniform(.05, .18)
        frequency = generator.uniform(.5, 1.5)
        phase = generator.uniform(0., 2. * math.pi)
        edge = across - curvature * np.sin(2. * math.pi * frequency * along + phase)
        water_fraction = generator.uniform(*settings['water_fraction'])
        water = edge <= np.quantile(edge, water_fraction)
        contrast = generator.uniform(*settings['shore_contrast'])
        water_cv = generator.uniform(*settings['water_cv'])
        land_cv = generator.uniform(*settings['land_cv'])
        local_mean = np.where(water, 1., contrast)
        local_cv = np.where(water, water_cv, land_cv)
        family = 'shore'
    else:
        contrast = generator.uniform(*settings['land_contrast'])
        local_mean = _land_trend(generator, x, y, contrast)
        cv_min, cv_max = settings['land_cv']
        cv_mid = .5 * (cv_min + cv_max)
        endpoints = [generator.uniform(cv_min, cv_mid), generator.uniform(cv_mid, cv_max)]
        if generator.random() < .5:
            endpoints.reverse()
        local_cv = endpoints[0] + (endpoints[1] - endpoints[0]) * (local_mean - 1.) / (contrast - 1.)
        family = 'land_texture'
    local_mean *= mean / local_mean.mean()
    return family, _latent_field(generator, 'GIG', local_mean, local_cv, size)
