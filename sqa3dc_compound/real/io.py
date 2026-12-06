import io
import numpy as np
from ..state import FIELDS,require
from ..registry import SCENES
IDS = ("c2__den1-jit3__o-den-jit","c2__den1-jit3__o-jit-den",
       "c3__den1-res2-gho3__o-den-res-gho","c5__den1-res2-jit3-gho1-crp2__o-den-res-jit-gho-crp",
       "c2__res2-jit3__o-res-jit","c2__res2-jit3__o-jit-res",
       "c2__gho2-crp2__o-gho-crp","c2__gho2-crp2__o-crp-gho")
JOBS = [(s,k) for s in SCENES for k in IDS]
LINEAGE = "lineage.npz"


def check(ok, detail, code="BLOCKED_REAL_IO"):
    require(ok,code,detail)


def decode(data):
    import torch
    allowed=[np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype("f4")),type(np.dtype("i8")),
             __import__("_codecs").encode]
    with torch.serialization.safe_globals(allowed):
        return torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)


def arrays(pth,bin_data,scene):
    raw=decode(pth)
    check(raw["scene_id"]==scene and set(raw)=={"coord","scene_id",*FIELDS},"public schema")
    check(len(bin_data)==8*len(raw["coord"]),"bin length","BLOCKED_SUPERPOINT")
    return raw,np.frombuffer(bin_data,dtype="<i8")


