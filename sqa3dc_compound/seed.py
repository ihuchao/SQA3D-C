"""Per-entity random fields, protocol sqa3dc_compound_v1."""
import hashlib
import numpy as np
from .registry import ORDER, PROTOCOL, SEED, canonical

STREAMS = frozenset(("density_select", "jitter_xyz", "ghost_count", "ghost_position",
                     "ghost_attribute", "crop_placement"))


def payload(scene_id, family, level, replicate, stream, entity_id=""):
    if (not isinstance(scene_id, str) or not scene_id or family not in ORDER
            or type(level) is not int or level not in (1, 2, 3)
            or type(replicate) is not int or replicate < 0
            or stream not in STREAMS or not isinstance(entity_id, str)):
        raise ValueError("Invalid seed identity")
    return dict(protocol=PROTOCOL, master_seed=SEED, scene_id=scene_id, family=family,
                level=level, replicate=replicate, stream=stream, entity_id=entity_id)


def compound_seed(scene_id, family, level, replicate, stream, entity_id=""):
    obj = payload(scene_id, family, level, replicate, stream, entity_id)
    return int.from_bytes(hashlib.sha256(canonical(obj)).digest()[:16], "little")


def raw_key(*identity):
    return int(np.random.PCG64(compound_seed(*identity)).random_raw())


def normal3(*identity):
    return np.random.Generator(np.random.PCG64(compound_seed(*identity))).standard_normal(3)


def uniform3(*identity):
    return np.random.Generator(np.random.PCG64(compound_seed(*identity))).random(3)
