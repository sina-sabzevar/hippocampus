"""Shared helpers: cached data, case selection, signed distance maps, condition labels."""
import numpy as np
from scipy import ndimage as ndi

PROTOCOLS = ["HarP", "Dryad", "CC359", "MSD"]
DIAGNOSES = ["CN", "MCI", "AD"]
STYLES = ["HarP", "Dryad", "MSD", "CC359_ge_15", "CC359_ge_3", "CC359_philips_15",
          "CC359_philips_3", "CC359_siemens_15", "CC359_siemens_3"]
SDF_CLIP = 6.0      # voxels; distance maps are clipped to +-SDF_CLIP and divided by it
IMG_SCALE = 3.0     # z-scored intensities are divided by this for the image generator
LOGVOL_MEAN, LOGVOL_SD = 8.2, 0.3


def load(path):
    """Return images X [N,48,64,48] float16, labels Y uint8 and the meta table M.

    M columns: dataset, split, case id, person id, group (diagnosis for HarP,
    vendor_field for CC359, 'young' for Dryad, empty for MSD)."""
    d = np.load(path)
    return d["X"], d["Y"], d["M"]


def select(M, expr):
    """Boolean mask of cases for which the Python expression holds.
    Names available in the expression: ds, sp, cid, subj, g."""
    return np.array([bool(eval(expr, {}, dict(ds=r[0], sp=r[1], cid=r[2], subj=r[3], g=r[4]))) for r in M])


def sdf(mask):
    """Signed distance in voxels, negative inside, zero half-way between voxels."""
    mask = mask > 0
    return np.where(mask, -(ndi.distance_transform_edt(mask) - 0.5),
                    ndi.distance_transform_edt(~mask) - 0.5).astype(np.float32)


def sdf_norm(mask):
    return np.clip(sdf(mask), -SDF_CLIP, SDF_CLIP) / SDF_CLIP


def index(names, value):
    """Position of value in names; len(names) is the 'unknown' class."""
    return names.index(value) if value in names else len(names)


def style_of(ds, g):
    return f"CC359_{g}" if ds == "CC359" else ds


def largest_component(mask):
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))
