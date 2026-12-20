"""Four-look fixtures in the same draw order as the original synthetic evaluation."""
import numpy as np

LEVELS = (.01, .1, 1., 10.)
FAMILIES = ("GIG", "Gamma", "InvGamma")
SECTIONS = ("1.1", "1.2", "1.3", "1.4")


def fixtures(section):
    if section not in SECTIONS:
        raise ValueError(section)
    if section == "1.1":
        increments = np.random.default_rng(20261108).gamma(1., 1., (3, 8, 144, 144))
        noises = increments[:, :4].sum(axis=1) / 4.
        for level in LEVELS:
            truth = np.full((144, 144), level, dtype=np.float32)
            for draw, noise in enumerate(noises):
                observed = (level * noise).astype(np.float32)
                yield dict(key=f"hom_X{level:g}_r{draw:02}_0_0", observed=observed,
                           truth=truth, level=level, draw=draw)
    elif section == "1.2":
        noise = np.random.default_rng(20262032).gamma(4., .25, (4, 320, 320))
        for direction in ("vertical", "horizontal"):
            coord = np.arange(320)[None, :] if direction == "vertical" else np.arange(320)[:, None]
            truth = np.broadcast_to(np.where(((coord + 3) // 16) % 2 == 0, .1, 1.), (320, 320)).astype(np.float32)
            for draw, observed in enumerate((truth[None] * noise).astype(np.float32)):
                yield dict(key=f"step_{direction}_r{draw:02}", observed=observed, truth=truth,
                           direction=direction)
    elif section == "1.3":
        shape = (4, 144, 144)
        truth = np.stack((np.random.default_rng(20262041).wald(.25, 25. / 36., size=shape),
                          np.random.default_rng(20262042).gamma(25. / 9., .09, size=shape),
                          (17. / 18.) / np.random.default_rng(20262043).gamma(43. / 9., 1., size=shape)
                          )).astype(np.float32)
        noise = np.random.default_rng(20262044).gamma(4., .25, (4, 4, 144, 144))
        observed = (truth[:, :, None] * noise[None]).astype(np.float32)
        for i, family in enumerate(FAMILIES):
            for repeat in range(4):
                for draw in range(4):
                    yield dict(key=f"iid_{family}_x{repeat:02}_r{draw:02}", family=family, repeat=repeat,
                               observed=observed[i, repeat, draw], truth=truth[i, repeat])
    else:
        row, col = np.indices((144, 144), dtype=np.float64)
        offset = col - (71.5 + 14 * np.sin(2 * np.pi * (row - 16) / 144))
        cv = .25 + .4 * np.clip((offset + 12) / 24, 0, 1)
        kappa = 1 / cv**2
        prior = np.stack((np.full_like(cv, -.5), .25 * kappa, kappa / .25))
        rows, cols = np.meshgrid(np.arange(12, 134, 8), np.arange(12, 134, 8), indexing="ij")
        ids = np.ravel_multi_index((rows.ravel(), cols.ravel()), (144, 144))
        region = np.where(np.abs(offset) <= 12, 1, np.where(cv < .5, 0, 2))
        for draw, seed in enumerate(np.random.SeedSequence(2026111104).spawn(4)):
            truth = np.random.default_rng(seed).wald(.25, .25 * kappa)
            noise = np.random.default_rng(seed.spawn_key + (2026111104, 1)).gamma(4, .25, truth.shape)
            yield dict(key=f"gradual_{draw:02}", observed=(truth * noise).astype(np.float32),
                       truth=truth, prior=prior, indices=ids, region=region)
