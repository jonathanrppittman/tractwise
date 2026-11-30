"""Bundle vocabulary and per-subject TractoInferno loading."""

from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.io.streamline import load_tractogram

# The 30 bundles delineated in TractoInferno (ds003900 README), in a fixed order.
BUNDLES = (
    "AF_L", "AF_R", "CC_Fr_1", "CC_Fr_2", "CC_Oc", "CC_Pa", "CC_Pr_Po",
    "CG_L", "CG_R", "FAT_L", "FAT_R", "FPT_L", "FPT_R", "IFOF_L", "IFOF_R",
    "ILF_L", "ILF_R", "MCP", "MdLF_L", "MdLF_R", "OR_ML_L", "OR_ML_R",
    "POPT_L", "POPT_R", "PYT_L", "PYT_R", "SLF_L", "SLF_R", "UF_L", "UF_R",
)  # fmt: skip
OTHER = len(BUNDLES)  # label index of the "other/implausible" class
CLASS_NAMES = (*BUNDLES, "other")
NUM_CLASSES = len(CLASS_NAMES)


def subject_dir(root: Path, split: str, subject: str) -> Path:
    return Path(root) / split / subject


def list_local_subjects(root: Path, split: str) -> list[str]:
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        return []
    return sorted(p.name for p in split_dir.iterdir() if p.name.startswith("sub-"))


def load_bundles(sub_dir: Path) -> dict[str, list[np.ndarray]]:
    """Load every available bundle of a subject as RAS+ mm streamlines."""
    sub = sub_dir.name
    bundles = {}
    for name in BUNDLES:
        path = sub_dir / "tractography" / f"{sub}__{name}.trk"
        if not path.exists():
            continue
        sft = load_tractogram(str(path), "same", bbox_valid_check=False)
        sft.to_rasmm()
        if len(sft):
            bundles[name] = list(sft.streamlines)
    return bundles


def wm_center(sub_dir: Path) -> np.ndarray:
    """Centroid (RAS+ mm) of the subject's white-matter mask, used to center."""
    img = nib.load(sub_dir / "mask" / f"{sub_dir.name}__mask_wm.nii.gz")
    ijk = np.argwhere(img.get_fdata() > 0).mean(axis=0)
    return nib.affines.apply_affine(img.affine, ijk).astype(np.float32)
