"""Pinned V1 synthetic adapter. No historical dataset, Torch, or local import hooks."""
import ast
import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np

from sqa3dc_compound.evaluation.common import PINS
from sqa3dc_compound.registry import OPS_SHA
from tools import generate_scene as room

WRITER = "build_scene.py"
SOURCES = {**room.EXTERNAL, WRITER: "accf24e90b9135923d94b53ddc3e3a5cc913bae0c7864bf6fe0e2052dfe64526"}
FAMILIES = {"density_sparsification": "den", "resolution_quantization": "res",
            "coordinate_jitter": "jit", "ghost_outlier": "gho", "partial_observation_crop": "crp"}
LEVELS = {"mild": 1, "moderate": 2, "severe": 3}


class Historical:
    def __init__(self, root):
        data = {}
        for name in SOURCES:
            try:
                raw = (root / name).read_bytes()
            except OSError as err:
                raise ValueError("BLOCKED_V1_SOURCE: cannot read " + name) from err
            if room.sha(raw) != SOURCES[name]:
                raise ValueError("BLOCKED_V1_SOURCE: pin mismatch: " + name)
            data[name] = raw
        operator, bench, config = room.EXTERNAL
        self.config = json.loads(data[config])
        if (SOURCES[operator] != OPS_SHA or self.config["corruptions"] != PINS["v1_parameters"]
                or self.config["replicate_id"] != 0):
            raise ValueError("BLOCKED_V1_SOURCE: protocol mismatch")

        def module(name):
            m = ModuleType(Path(name).stem)
            m.__file__ = str(root / name)
            exec(compile(data[name], name, "exec"), m.__dict__)
            return m

        ops = module(operator)
        self.seed = module(bench).seed
        # Execute the writer's actual dispatch table and pure production functions
        # from verified bytes, without importing its CLI, Torch or data readers.
        tree = ast.parse(data[WRITER])
        functions = {"align", "unalign", "remap_superpoints", "degraded_superpoints"}
        tree.body = [n for n in tree.body if
                     (isinstance(n, ast.FunctionDef) and n.name in functions) or
                     (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                      and n.targets[0].id == "OPERATORS")]
        ns = {"np": np, "CONFIG": self.config, **{n: getattr(ops, n) for n in dir(ops) if n.startswith("apply_")}}
        exec(compile(tree, WRITER, "exec"), ns)
        self.ops, self.align, self.unalign, self.groups = (ns[k] for k in
            ("OPERATORS", "align", "unalign", "degraded_superpoints"))
        if self.ops.keys() != FAMILIES.keys():
            raise ValueError("BLOCKED_V1_SOURCE: unexpected dispatch table")

    def produce(self, clean, sid):
        family, severity = sid.split("__")
        level = LEVELS[severity]
        seed = self.seed(clean.scene_id, family, severity)
        params = self.config["corruptions"][family][severity]
        x, attrs, meta = self.ops[family](self.align(clean.xyz, clean.alignment),
            clean.point_attributes, params, np.random.default_rng(seed))
        n = len(clean.xyz)
        groups, group_meta = self.groups(family, clean.superpoint_state, attrs, x, n)
        if "retained_clean_point_indices" in attrs:
            ids = tuple(clean.stable_ids[i] for i in attrs["retained_clean_point_indices"])
        elif family == "ghost_outlier":
            ids = clean.stable_ids + tuple(f"ghost:gho:{level}:{i}" for i in range(len(x)-n))
            if not np.array_equal(attrs["outlier_mask"], np.arange(len(x)) >= n):
                raise ValueError("unknown historical ghost lineage")
        elif meta["one_to_one_point_correspondence"] and len(x) == n:
            ids = clean.stable_ids
        else:
            raise ValueError("unknown historical lineage")
        state = replace(clean, xyz=self.unalign(x, clean.alignment).astype(clean.xyz.dtype),
            stable_ids=ids, origin=np.asarray(attrs.get("outlier_mask", np.zeros(len(x))), dtype="u1"),
            point_attributes={k: np.asarray(attrs[k], dtype=v.dtype) for k, v in clean.point_attributes.items()},
            superpoint_state=groups)
        return state, str(seed), params, dict(operator=meta, superpoints=group_meta)
