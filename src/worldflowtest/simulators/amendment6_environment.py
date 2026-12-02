"""Pure, fail-closed MetaDrive environment identity for Amendment #6.

The contract records only configuration that can change A6 physics timing,
actor identity, observation/action mode, traffic, or termination semantics.
Dataset paths, scenario counts and the training horizon remain runtime-bound,
but their types and profile-specific constraints are validated as well.

Importing this module does not import MetaDrive or construct an environment.
It is safe for static/synthetic review and does not authorize execution.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib
import inspect
from importlib.metadata import (
    PackageNotFoundError,
    distribution as package_distribution,
    version as distribution_version,
)
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import CodeType, FunctionType, ModuleType
from typing import Any, Mapping, cast

import numpy as np
from ..provenance import ProvenanceError, canonical_json, file_sha256


AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA = (
    "worldflowtest.amendment6_metadrive_environment"
)
AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA_VERSION = 2
AMENDMENT6_METADRIVE_DISTRIBUTION = "metadrive-simulator"
AMENDMENT6_METADRIVE_VERSION = "0.4.3"
AMENDMENT6_METADRIVE_INSTALLATION_LEDGER_SCHEMA = (
    "worldflowtest.amendment6_metadrive_installation_ledger_v2"
)
AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_SCHEMA = (
    "worldflowtest.amendment6_environment_instance_v5"
)
AMENDMENT6_RESET_SCOPED_CONFIG_SCHEMA = (
    "worldflowtest.amendment6_reset_scoped_config_v1"
)
AMENDMENT6_RUNTIME_IMPORT_RESOLUTION_SCHEMA = (
    "worldflowtest.amendment6_runtime_import_resolution_v2"
)
AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_ATTRIBUTE = (
    "worldflowtest_amendment6_metadrive_environment_contract_sha256"
)
AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_ATTRIBUTE = (
    "worldflowtest_amendment6_metadrive_environment_instance_sha256"
)

_PROFILES = frozenset(("training", "evaluation"))
_SCENE_SCOPED_AGENT_CONFIG_KEYS = (
    "spawn_position_heading",
    "spawn_velocity",
    "width",
    "length",
    "height",
)
_SCENE_SCOPED_AGENT_CONFIG_MARKER = (
    "worldflowtest_scene_scoped_scenario_map_manager_v1"
)


def _runtime_code_projection(code: CodeType) -> dict[str, object]:
    """Project a code object without marshal's process-local intern state."""

    def constant(value: object) -> object:
        if value is None or value is Ellipsis or type(value) in (bool, int, str):
            return {"type": type(value).__name__, "value": value}
        if type(value) is float:
            return {"type": "float", "hex": value.hex()}
        if type(value) is complex:
            return {
                "type": "complex",
                "real_hex": value.real.hex(),
                "imag_hex": value.imag.hex(),
            }
        if type(value) is bytes:
            return {"type": "bytes", "hex": value.hex()}
        if type(value) is tuple:
            return {"type": "tuple", "items": [constant(item) for item in value]}
        if type(value) is frozenset:
            items = [constant(item) for item in value]
            return {
                "type": "frozenset",
                "items": sorted(
                    items,
                    key=lambda item: json.dumps(
                        item,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                ),
            }
        if isinstance(value, CodeType):
            return {"type": "code", "projection": _runtime_code_projection(value)}
        return {
            "type": (
                f"{type(value).__module__}:"
                f"{type(value).__qualname__}"
            )
        }

    try:
        source_path = str(Path(code.co_filename).resolve(strict=True))
    except OSError:
        source_path = str(Path(code.co_filename).expanduser().resolve())
    return {
        "argcount": code.co_argcount,
        "posonlyargcount": code.co_posonlyargcount,
        "kwonlyargcount": code.co_kwonlyargcount,
        "nlocals": code.co_nlocals,
        "stacksize": code.co_stacksize,
        "flags": code.co_flags,
        "code_hex": code.co_code.hex(),
        "constants": [constant(item) for item in code.co_consts],
        "names": list(code.co_names),
        "varnames": list(code.co_varnames),
        "freevars": list(code.co_freevars),
        "cellvars": list(code.co_cellvars),
        "filename": source_path,
        "name": code.co_name,
        "qualname": getattr(code, "co_qualname", code.co_name),
        "first_line": code.co_firstlineno,
        "line_table_hex": getattr(code, "co_linetable", code.co_lnotab).hex(),
        "exception_table_hex": getattr(code, "co_exceptiontable", b"").hex(),
    }


def _runtime_immutable_callable_state(
    value: object,
    *,
    label: str,
) -> object:
    """Project immutable callable state; reject mutable/opaque behavior inputs."""

    if value is None or type(value) in (bool, int, str):
        return {"type": type(value).__name__, "value": value}
    if type(value) is float:
        if not math.isfinite(value):
            raise Amendment6EnvironmentContractError(
                f"{label} contains a non-finite float"
            )
        return {"type": "float", "hex": value.hex()}
    if type(value) is bytes:
        return {"type": "bytes", "hex": value.hex()}
    if type(value) is tuple:
        return {
            "type": "tuple",
            "items": [
                _runtime_immutable_callable_state(
                    item,
                    label=f"{label}[{index}]",
                )
                for index, item in enumerate(value)
            ],
        }
    if type(value) is frozenset:
        items = [
            _runtime_immutable_callable_state(item, label=f"{label} item")
            for item in value
        ]
        return {
            "type": "frozenset",
            "items": sorted(
                items,
                key=lambda item: json.dumps(
                    item,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
            ),
        }
    raise Amendment6EnvironmentContractError(
        f"{label} contains mutable or unsupported state of type "
        f"{type(value).__module__}:{type(value).__qualname__}"
    )


def _runtime_callable_state_fingerprint(
    value: FunctionType,
) -> dict[str, object]:
    defaults = value.__defaults__
    kwdefaults = value.__kwdefaults__
    closure = value.__closure__
    if kwdefaults is not None and any(
        type(key) is not str or not key for key in kwdefaults
    ):
        raise Amendment6EnvironmentContractError(
            "A6 callable keyword-default names are invalid"
        )
    closure_rows: list[dict[str, object]] | None = None
    if closure is not None:
        if len(closure) != len(value.__code__.co_freevars):
            raise Amendment6EnvironmentContractError(
                "A6 callable closure/freevar arity mismatch"
            )
        closure_rows = []
        for name, cell in zip(value.__code__.co_freevars, closure):
            try:
                cell_value = cell.cell_contents
            except ValueError as error:
                raise Amendment6EnvironmentContractError(
                    "A6 callable contains an empty closure cell"
                ) from error
            closure_rows.append(
                {
                    "name": name,
                    "value": _runtime_immutable_callable_state(
                        cell_value,
                        label=f"A6 callable closure {name}",
                    ),
                }
            )
    return {
        "schema": "worldflowtest.amendment6_callable_state_v1",
        "defaults": (
            None
            if defaults is None
            else _runtime_immutable_callable_state(
                defaults,
                label="A6 callable positional defaults",
            )
        ),
        "kwdefaults": (
            None
            if kwdefaults is None
            else {
                key: _runtime_immutable_callable_state(
                    kwdefaults[key],
                    label=f"A6 callable keyword default {key}",
                )
                for key in sorted(kwdefaults)
            }
        ),
        "closure": closure_rows,
    }


def _runtime_function_fingerprint(
    value: FunctionType,
    *,
    bind_callable_state: bool = False,
) -> dict[str, object]:
    projection = _runtime_code_projection(value.__code__)
    payload: dict[str, object] = {
        "qualname": value.__qualname__,
        "code_sha256": _canonical_sha256(projection),
        "source_path": projection["filename"],
        "first_line": projection["first_line"],
    }
    if bind_callable_state:
        payload["callable_state"] = _runtime_callable_state_fingerprint(value)
    return payload


def _runtime_ego_action_fingerprint(value: FunctionType) -> dict[str, object]:
    """Fingerprint action code and every behavior-relevant module global.

    This projection is intentionally stricter than the general MetaDrive class
    fingerprint.  Action functions are executable VUT identity: every global
    that a reachable same-module function/method names must therefore be either
    immutable and canonical, a stable external symbol/module, or a same-module
    callable/class whose contents are recursively covered below.
    """

    module_name = value.__module__
    pending: list[object] = [value]
    seen: set[str] = set()
    functions: dict[str, object] = {}
    classes: dict[str, object] = {}

    def stable_symbol(dependency: object, *, label: str) -> str:
        identity = _symbol_identity(dependency, label=label)
        dependency_module, _, _ = identity.partition(":")
        if dependency_module == module_name:
            raise Amendment6EnvironmentContractError(
                f"{label} is same-module executable state without recursive "
                "function/class coverage"
            )
        return identity

    def project_dependency(dependency: object, *, label: str) -> object:
        if isinstance(dependency, ModuleType):
            if type(dependency.__name__) is not str or not dependency.__name__:
                raise Amendment6EnvironmentContractError(
                    f"{label} has no stable imported-module name"
                )
            return {"type": "imported_module", "module": dependency.__name__}
        if isinstance(dependency, FunctionType):
            identity = _symbol_identity(dependency, label=label)
            if dependency.__module__ == module_name:
                pending.append(dependency)
                return {"type": "same_module_function", "symbol": identity}
            return {
                "type": "imported_callable",
                "symbol": stable_symbol(dependency, label=label),
            }
        if inspect.isclass(dependency):
            identity = _symbol_identity(dependency, label=label)
            if getattr(dependency, "__module__", None) == module_name:
                pending.append(dependency)
                return {"type": "same_module_class", "symbol": identity}
            return {
                "type": "imported_class",
                "symbol": stable_symbol(dependency, label=label),
            }
        if callable(dependency):
            return {
                "type": "imported_callable",
                "symbol": stable_symbol(dependency, label=label),
            }
        return _runtime_immutable_callable_state(dependency, label=label)

    def function_projection(function: FunctionType) -> dict[str, object]:
        fingerprint = _runtime_function_fingerprint(
            function,
            bind_callable_state=True,
        )
        referenced_globals: dict[str, object] = {}
        for name in sorted(set(function.__code__.co_names)):
            if name not in function.__globals__:
                continue
            referenced_globals[name] = project_dependency(
                function.__globals__[name],
                label=(
                    "A6 ego_action global "
                    f"{function.__module__}:{function.__qualname__}.{name}"
                ),
            )
        fingerprint["referenced_globals"] = referenced_globals
        return fingerprint

    def method_symbol(
        function: FunctionType,
        *,
        label: str,
    ) -> dict[str, object]:
        identity = _symbol_identity(function, label=label)
        if function.__module__ != module_name:
            return {
                "type": "imported_callable",
                "symbol": stable_symbol(function, label=label),
            }
        pending.append(function)
        return {"type": "same_module_function", "symbol": identity}

    def class_projection(class_object: object) -> dict[str, object]:
        if not inspect.isclass(class_object):
            raise Amendment6EnvironmentContractError(
                "A6 ego_action class dependency is not a class"
            )
        class_value = cast(type[Any], class_object)
        class_identity = _symbol_identity(
            class_value,
            label="A6 ego_action module class",
        )
        bases = [
            project_dependency(
                base,
                label=f"A6 ego_action class base {class_identity}",
            )
            for base in class_value.__bases__
        ]
        namespace: dict[str, object] = {}
        metadata_names = {
            "__dict__",
            "__doc__",
            "__module__",
            "__qualname__",
            "__weakref__",
        }
        for name, member in sorted(class_value.__dict__.items()):
            if name in metadata_names:
                continue
            if isinstance(member, FunctionType):
                namespace[name] = {
                    "kind": "method",
                    "binding": method_symbol(
                        member,
                        label=f"A6 ego_action class method {class_identity}.{name}",
                    ),
                }
                continue
            if isinstance(member, (staticmethod, classmethod)) and isinstance(
                member.__func__, FunctionType
            ):
                namespace[name] = {
                    "kind": type(member).__name__,
                    "binding": method_symbol(
                        member.__func__,
                        label=f"A6 ego_action class method {class_identity}.{name}",
                    ),
                }
                continue
            if isinstance(member, property):
                namespace[name] = {
                    "kind": "property",
                    "accessors": {
                        accessor_name: method_symbol(
                            accessor,
                            label=(
                                "A6 ego_action class property "
                                f"{class_identity}.{name}.{accessor_name}"
                            ),
                        )
                        for accessor_name, accessor in (
                            ("get", member.fget),
                            ("set", member.fset),
                            ("delete", member.fdel),
                        )
                        if isinstance(accessor, FunctionType)
                    },
                }
                continue
            namespace[name] = {
                "kind": "class_attribute",
                "binding": project_dependency(
                    member,
                    label=f"A6 ego_action class attribute {class_identity}.{name}",
                ),
            }
        return {
            "class_identity": class_identity,
            "metaclass": project_dependency(
                type(class_value),
                label=f"A6 ego_action metaclass {class_identity}",
            ),
            "bases": bases,
            "namespace": namespace,
        }

    while pending:
        dependency = pending.pop()
        identity = _symbol_identity(
            dependency,
            label="A6 ego_action module dependency",
        )
        if identity in seen:
            continue
        seen.add(identity)
        if isinstance(dependency, FunctionType):
            functions[identity] = function_projection(dependency)
            continue
        if not inspect.isclass(dependency):
            raise Amendment6EnvironmentContractError(
                "A6 ego_action dependency is not a function or class"
            )
        classes[identity] = class_projection(dependency)

    return {
        "schema": "worldflowtest.amendment6_ego_action_runtime_fingerprint_v4",
        "module": module_name,
        "entrypoint": _symbol_identity(value, label="A6 ego_action"),
        "module_functions": {
            key: functions[key] for key in sorted(functions)
        },
        "module_classes": {key: classes[key] for key in sorted(classes)},
    }


def _runtime_class_fingerprint(
    value: object,
    *,
    bind_callable_state: bool = False,
) -> dict[str, object]:
    """Fingerprint every live class namespace in the complete MRO."""

    if not inspect.isclass(value):
        raise Amendment6EnvironmentContractError(
            "A6 runtime class fingerprint requires a class"
        )
    class_value = cast(type[Any], value)
    rows: list[dict[str, object]] = []
    for base in class_value.__mro__:
        methods: dict[str, object] = {}
        constants: dict[str, object] = {}
        for name, member in sorted(base.__dict__.items()):
            function: FunctionType | None = None
            if isinstance(member, FunctionType):
                function = member
            elif isinstance(member, (staticmethod, classmethod)) and isinstance(
                member.__func__, FunctionType
            ):
                function = member.__func__
            if function is not None:
                methods[name] = _runtime_function_fingerprint(
                    function,
                    bind_callable_state=bind_callable_state,
                )
                continue
            if isinstance(member, property):
                accessors = {
                    label: _runtime_function_fingerprint(
                        accessor,
                        bind_callable_state=bind_callable_state,
                    )
                    for label, accessor in (
                        ("get", member.fget),
                        ("set", member.fset),
                        ("delete", member.fdel),
                    )
                    if isinstance(accessor, FunctionType)
                }
                methods[name] = {"property": accessors}
                continue
            if name.startswith("__") and name.endswith("__"):
                continue
            if member is None or type(member) in (bool, int, str):
                constants[name] = member
            elif type(member) is float and math.isfinite(member):
                constants[name] = {"float_hex": member.hex()}
            elif inspect.isclass(member) or inspect.isfunction(member):
                constants[name] = {
                    "symbol": _symbol_identity(
                        member,
                        label=f"{base.__name__}.{name}",
                    )
                }
            else:
                constants[name] = {
                    "type": (
                        f"{type(member).__module__}:"
                        f"{type(member).__qualname__}"
                    )
                }
        rows.append(
            {
                "identity": _symbol_identity(
                    base,
                    label="A6 runtime MRO class",
                ),
                "methods": methods,
                "constants": constants,
            }
        )
    payload: dict[str, object] = {
        "schema": (
            "worldflowtest.amendment6_runtime_class_fingerprint_v4_callable_state"
            if bind_callable_state
            else "worldflowtest.amendment6_runtime_class_fingerprint_v3"
        ),
        "class_identity": _symbol_identity(
            class_value,
            label="A6 runtime class",
        ),
        "metaclass_identity": _symbol_identity(
            type(class_value),
            label="A6 runtime metaclass",
        ),
        "mro": rows,
    }
    payload["logical_sha256"] = _canonical_sha256(payload)
    return payload


@lru_cache(maxsize=32)
def _clean_runtime_class_fingerprint(
    identity: str,
    source_path: str,
    source_sha256: str,
    installation_sha256: str,
) -> dict[str, object]:
    """Fingerprint a clean import in isolated mode to defeat live monkeypatches."""

    # Both digests intentionally participate in the cache key.  External VUT
    # policy code is outside the MetaDrive ledger and must invalidate a cached
    # clean fingerprint when its source bytes change at the same path.
    del source_sha256, installation_sha256
    module_name, separator, qualname = identity.partition(":")
    if not separator:
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime class identity is malformed"
        )
    source = Path(source_path).resolve(strict=True)
    import_root = source.parent
    for _ in module_name.split(".")[1:]:
        import_root = import_root.parent
    project_src = Path(__file__).resolve().parents[2]
    script = "\n".join(
        (
            "import importlib, json, sys",
            "sys.path.insert(0, sys.argv[2])",
            "sys.path.insert(0, sys.argv[1])",
            "from worldflowtest.simulators.amendment6_environment "
            "import _runtime_class_fingerprint",
            "obj = importlib.import_module(sys.argv[3])",
            "for part in sys.argv[4].split('.'):",
            "    obj = getattr(obj, part)",
            "print(json.dumps(_runtime_class_fingerprint(obj), "
            "sort_keys=True, separators=(',', ':'), allow_nan=False))",
        )
    )
    child_environment = dict(os.environ)
    child_environment.pop("PYTHONPATH", None)
    child_environment.pop("PYTHONHOME", None)
    child_environment["MPLCONFIGDIR"] = "/tmp/worldflowtest-matplotlib"
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                script,
                str(project_src),
                str(import_root),
                module_name,
                qualname,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env=child_environment,
        )
        result = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime-class fingerprint failed"
        ) from error
    if not isinstance(result, dict):
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime-class fingerprint is invalid"
        )
    return cast(dict[str, object], result)


@lru_cache(maxsize=32)
def _clean_runtime_function_fingerprint(
    identity: str,
    source_path: str,
    source_sha256: str,
) -> dict[str, object]:
    """Fingerprint one module-exported function in an isolated interpreter."""

    del source_sha256
    module_name, separator, qualname = identity.partition(":")
    if not separator:
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime function identity is malformed"
        )
    source = Path(source_path).resolve(strict=True)
    import_root = source.parent
    for _ in module_name.split(".")[1:]:
        import_root = import_root.parent
    project_src = Path(__file__).resolve().parents[2]
    script = "\n".join(
        (
            "import importlib, json, sys",
            "sys.path.insert(0, sys.argv[2])",
            "sys.path.insert(0, sys.argv[1])",
            "from worldflowtest.simulators.amendment6_environment "
            "import _runtime_ego_action_fingerprint",
            "obj = importlib.import_module(sys.argv[3])",
            "for part in sys.argv[4].split('.'):",
            "    obj = getattr(obj, part)",
            "print(json.dumps(_runtime_ego_action_fingerprint(obj), "
            "sort_keys=True, separators=(',', ':'), allow_nan=False))",
        )
    )
    child_environment = dict(os.environ)
    child_environment.pop("PYTHONPATH", None)
    child_environment.pop("PYTHONHOME", None)
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                script,
                str(project_src),
                str(import_root),
                module_name,
                qualname,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env=child_environment,
        )
        result = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime-function fingerprint failed"
        ) from error
    if not isinstance(result, dict):
        raise Amendment6EnvironmentContractError(
            "A6 clean runtime-function fingerprint is invalid"
        )
    return cast(dict[str, object], result)


def build_amendment6_ego_action_identity_binding(
    ego_action: object,
) -> dict[str, object]:
    """Physically bind the exact module-exported function that drives the VUT."""

    if not isinstance(ego_action, FunctionType):
        raise Amendment6EnvironmentContractError(
            "A6 ego_action must be a stable module-exported Python function"
        )
    if (
        ego_action.__closure__ is not None
        or ego_action.__defaults__ is not None
        or ego_action.__kwdefaults__ is not None
    ):
        raise Amendment6EnvironmentContractError(
            "A6 ego_action must not carry closure or mutable default state"
        )
    identity = _symbol_identity(ego_action, label="A6 ego_action")
    module_name, _, qualname = identity.partition(":")
    resolved: object = importlib.import_module(module_name)
    for component in qualname.split("."):
        try:
            resolved = getattr(resolved, component)
        except AttributeError as error:
            raise Amendment6EnvironmentContractError(
                "A6 ego_action is not exported by its declared module"
            ) from error
    if resolved is not ego_action:
        raise Amendment6EnvironmentContractError(
            "A6 ego_action is not the declared module export"
        )
    try:
        source = Path(inspect.getfile(ego_action)).resolve(strict=True)
    except (OSError, TypeError) as error:
        raise Amendment6EnvironmentContractError(
            "A6 ego_action has no physical source file"
        ) from error
    source_sha = file_sha256(source)
    live_fingerprint = _runtime_ego_action_fingerprint(ego_action)
    clean_fingerprint = _clean_runtime_function_fingerprint(
        identity,
        str(source),
        source_sha,
    )
    if live_fingerprint != clean_fingerprint:
        raise Amendment6EnvironmentContractError(
            "A6 ego_action code differs from a clean import"
        )
    from ..types import build_amendment6_ego_action_identity_binding as build

    return build(
        callable_identity=identity,
        callable_source_path=str(source),
        callable_source_sha256=source_sha,
        runtime_fingerprint_sha256=_canonical_sha256(live_fingerprint),
    )
_PHYSICS_DEPENDENCY_VERSIONS = {
    "panda3d": "1.10.13",
    "numpy": "1.26.4",
    "gymnasium": "1.3.0",
    "scipy": "1.13.1",
}
_COMMON_FIXED_CONFIG: dict[str, object] = {
    # Single-agent continuous control and deterministic actor lifecycle.
    "random_agent_model": False,
    "num_agents": 1,
    "is_multi_agent": False,
    "allow_respawn": False,
    "delay_done": 0,
    "manual_control": False,
    "discrete_action": False,
    "use_multi_discrete": False,
    "action_check": False,
    "image_observation": False,
    "use_render": False,
    "disable_collision": False,
    "show_sidewalk": False,
    "use_bounding_box": False,
    # MetaDrive 0.4.3 advances 0.02 s five times per environment transition.
    "physics_world_step_size": 0.02,
    "decision_repeat": 5,
    # Scenario/traffic identity used by the event/contact adapter.
    "sequential_seed": False,
    "worker_index": 0,
    "num_workers": 1,
    "curriculum_level": 1,
    "no_traffic": False,
    "no_static_vehicles": False,
    "no_light": False,
    "reactive_traffic": True,
    "filter_overlapping_car": True,
    "default_vehicle_in_traffic": False,
    "skip_missing_light": True,
    "static_traffic_object": True,
    "set_static": False,
    "force_reuse_object_name": True,
    "store_map": True,
    "store_data": True,
    "need_lane_localization": True,
    "no_map": False,
    "map_region_size": 512,
    "cull_lanes_outside_map": True,
    # Exact MetaDrive/A6 predicate and native termination interaction.
    "max_lateral_dist": 4.0,
    "relax_out_of_road_done": True,
    "out_of_route_done": False,
    "crash_vehicle_done": True,
    "crash_object_done": True,
    "crash_human_done": True,
    "truncate_as_terminate": False,
    "allowed_more_steps": None,
}
_COMMON_FIXED_VEHICLE_CONFIG: dict[str, object] = {
    "vehicle_model": "default",
    "enable_reverse": False,
    "no_wheel_friction": False,
    "show_navi_mark": False,
    "show_dest_mark": False,
    "show_lidar": False,
    "show_side_detector": False,
    "show_lane_line_detector": False,
    "lidar": {
        "num_lasers": 120,
        "distance": 50,
        "num_others": 0,
        "gaussian_noise": 0.0,
        "dropout_prob": 0.0,
        "add_others_navi": False,
    },
    "side_detector": {
        "num_lasers": 12,
        "distance": 50,
        "gaussian_noise": 0.0,
        "dropout_prob": 0.0,
    },
    "lane_line_detector": {
        "num_lasers": 0,
        "distance": 50,
        "gaussian_noise": 0.0,
        "dropout_prob": 0.0,
    },
}


class Amendment6EnvironmentContractError(RuntimeError):
    """Raised before an environment can run with a different A6 identity."""


def _canonical_json(value: object) -> str:
    """Project-wide canonical JSON, reported as an A6 contract failure."""

    try:
        return canonical_json(value)
    except ProvenanceError as error:
        raise ValueError("A6 environment contract is not canonical JSON") from error


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def amendment6_metadrive_environment_contract() -> dict[str, object]:
    """Return a detached JSON-safe copy of the approved static contract."""

    return {
        "schema_name": AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA,
        "schema_version": AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA_VERSION,
        "distribution": AMENDMENT6_METADRIVE_DISTRIBUTION,
        "distribution_version": AMENDMENT6_METADRIVE_VERSION,
        "environment_class": "metadrive.envs.scenario_env:ScenarioEnv",
        "fixed_config": deepcopy(_COMMON_FIXED_CONFIG),
        "fixed_vehicle_config": deepcopy(_COMMON_FIXED_VEHICLE_CONFIG),
        "profile_contract": {
            "training": {
                "horizon": "positive_integer_from_frozen_training_config",
                "agent_policy": "metadrive.policy.env_input_policy:EnvInputPolicy",
                "runtime_view_split": "train",
                "runtime_view_role": "ppo_training",
            },
            "evaluation": {
                "horizon": None,
                "agent_policy": "externally_pinned_vut_policy",
                "runtime_view_split": "val",
                "runtime_view_role": "kill_gate",
            },
        },
        "runtime_bound_config": {
            "data_directory": "non_empty_string",
            "start_scenario_index": 0,
            "num_scenarios": "positive_integer",
            "construction_verification": (
                "canonical_runtime_view_loader_with_verify_files_true"
            ),
        },
        "route_completion_contract": {
            "raw": "finite_exact_navigation_value",
            "reported": "min(max(raw,0.0),1.0)",
            "backward_predicate": "raw<-0.1",
        },
        "installation_identity_contract": {
            "metadrive_package_files": (
                "all physical metadrive package-tree files except pycache/pyc, "
                "with recorded/unrecorded path membership"
            ),
            "metadrive_metadata": "distribution METADATA and RECORD",
            "physics_dependency_distributions": dict(
                _PHYSICS_DEPENDENCY_VERSIONS
            ),
            "physics_dependency_files": (
                "all distribution-recorded files except pycache/pyc"
            ),
            "binding": "runtime_instance_sha256",
        },
    }


AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256 = _canonical_sha256(
    amendment6_metadrive_environment_contract()
)


def validate_amendment6_metadrive_distribution() -> str:
    """Validate the audited distribution version without importing MetaDrive."""

    try:
        installed = distribution_version(AMENDMENT6_METADRIVE_DISTRIBUTION)
    except PackageNotFoundError as error:
        raise Amendment6EnvironmentContractError(
            "MetaDrive distribution is unavailable"
        ) from error
    if installed != AMENDMENT6_METADRIVE_VERSION:
        raise Amendment6EnvironmentContractError(
            "A6 is audited only for MetaDrive "
            f"{AMENDMENT6_METADRIVE_VERSION}, got {installed}"
        )
    return installed


def _distribution_physical_identity(name: str) -> dict[str, object]:
    try:
        installed_distribution = package_distribution(name)
    except PackageNotFoundError as error:
        raise Amendment6EnvironmentContractError(
            f"required A6 distribution {name!r} is unavailable"
        ) from error
    files = installed_distribution.files
    if files is None:
        raise Amendment6EnvironmentContractError(
            f"required A6 distribution {name!r} exposes no file ledger"
        )
    rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []
    for entry in files:
        relative = str(entry).replace("\\", "/")
        if "/__pycache__/" in relative or relative.endswith(".pyc"):
            continue
        path = Path(str(installed_distribution.locate_file(entry))).resolve(
            strict=True
        )
        if not path.is_file():
            raise Amendment6EnvironmentContractError(
                f"required A6 distribution file is absent: {name}:{relative}"
            )
        row = {
            "path": relative,
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        if relative.endswith((".dist-info/METADATA", ".dist-info/RECORD")):
            metadata_rows.append(row)
        else:
            rows.append(row)
    rows.sort(key=lambda row: str(row["path"]))
    metadata_rows.sort(key=lambda row: str(row["path"]))
    if not rows or len(metadata_rows) != 2:
        raise Amendment6EnvironmentContractError(
            f"required A6 distribution {name!r} lacks files or metadata identity"
        )
    return {
        "distribution": name,
        "version": installed_distribution.version,
        "distribution_file_count": len(rows),
        "distribution_files": rows,
        "metadata_files": metadata_rows,
    }


def _build_amendment6_metadrive_installation_ledger() -> dict[str, object]:
    """Hash the installed MetaDrive code/assets without importing MetaDrive."""

    validate_amendment6_metadrive_distribution()
    installed_distribution = package_distribution(
        AMENDMENT6_METADRIVE_DISTRIBUTION
    )
    files = installed_distribution.files
    if files is None:
        raise Amendment6EnvironmentContractError(
            "MetaDrive distribution exposes no physical file ledger"
        )
    rows: list[dict[str, object]] = []
    metadata_rows: list[dict[str, object]] = []
    for entry in files:
        relative = str(entry).replace("\\", "/")
        is_package_file = relative.startswith("metadrive/") and (
            "/__pycache__/" not in relative and not relative.endswith(".pyc")
        )
        is_distribution_metadata = relative.endswith(
            (".dist-info/METADATA", ".dist-info/RECORD")
        )
        if not is_package_file and not is_distribution_metadata:
            continue
        path = Path(str(installed_distribution.locate_file(entry))).resolve(
            strict=True
        )
        if not path.is_file():
            raise Amendment6EnvironmentContractError(
                f"MetaDrive installation file is absent: {relative}"
            )
        row = {
            "path": relative,
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
        (rows if is_package_file else metadata_rows).append(row)
    rows.sort(key=lambda row: str(row["path"]))
    metadata_rows.sort(key=lambda row: str(row["path"]))
    if not rows or len(metadata_rows) != 2:
        raise Amendment6EnvironmentContractError(
            "MetaDrive code/assets or METADATA/RECORD ledger is incomplete"
        )
    package_root = Path(str(installed_distribution.locate_file("metadrive")))
    if not package_root.is_dir():
        raise Amendment6EnvironmentContractError(
            "MetaDrive package root is absent from the installed distribution"
        )
    actual_package_paths: set[str] = set()
    for path in package_root.rglob("*"):
        relative_parts = path.relative_to(package_root).parts
        if "__pycache__" in relative_parts or path.name.endswith(".pyc"):
            continue
        if path.is_symlink():
            raise Amendment6EnvironmentContractError(
                f"MetaDrive package contains an unaudited symlink: {path}"
            )
        if path.is_file():
            actual_package_paths.add(
                "metadrive/" + path.relative_to(package_root).as_posix()
            )
    recorded_package_paths = {str(row["path"]) for row in rows}
    missing_paths = recorded_package_paths - actual_package_paths
    if missing_paths:
        raise Amendment6EnvironmentContractError(
            "MetaDrive package tree is missing distribution-recorded files: "
            f"{sorted(missing_paths)[:5]}"
        )
    unrecorded_package_paths = actual_package_paths - recorded_package_paths
    for relative in sorted(unrecorded_package_paths):
        path = package_root / Path(relative).relative_to("metadrive")
        rows.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    rows.sort(key=lambda row: str(row["path"]))
    dependencies = [
        _distribution_physical_identity(name)
        for name in _PHYSICS_DEPENDENCY_VERSIONS
    ]
    payload: dict[str, object] = {
        "schema": AMENDMENT6_METADRIVE_INSTALLATION_LEDGER_SCHEMA,
        "metadrive_distribution": AMENDMENT6_METADRIVE_DISTRIBUTION,
        "metadrive_version": AMENDMENT6_METADRIVE_VERSION,
        "package_file_count": len(rows),
        "package_files": rows,
        "distribution_recorded_package_paths": sorted(recorded_package_paths),
        "unrecorded_package_paths": sorted(unrecorded_package_paths),
        "distribution_metadata_files": metadata_rows,
        "physics_dependency_distributions": dependencies,
    }
    payload["logical_sha256"] = _canonical_sha256(payload)
    return payload


@lru_cache(maxsize=1)
def _cached_amendment6_metadrive_installation_ledger_json() -> str:
    return _canonical_json(_build_amendment6_metadrive_installation_ledger())


def build_amendment6_metadrive_installation_ledger(
    *, refresh: bool = False
) -> dict[str, object]:
    """Return a detached physical installation ledger.

    ``refresh=True`` is intended for a future pre/post-run integrity check.  A
    bridge otherwise computes the 168+ MB asset/code ledger once, then binds
    its digest into every resolved environment-instance identity.
    """

    if type(refresh) is not bool:
        raise TypeError("refresh must be a native boolean")
    if refresh:
        _cached_amendment6_metadrive_installation_ledger_json.cache_clear()
    return json.loads(_cached_amendment6_metadrive_installation_ledger_json())


def _validate_sha256(value: object, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        or value == "0" * 64
    ):
        raise Amendment6EnvironmentContractError(f"{label} is invalid")
    return value


def _validate_file_identity_rows(
    value: object,
    *,
    label: str,
    exact_count: int | None = None,
) -> list[Mapping[str, object]]:
    if type(value) is not list or (exact_count is None and not value):
        raise Amendment6EnvironmentContractError(f"{label} is empty or invalid")
    if exact_count is not None and len(value) != exact_count:
        raise Amendment6EnvironmentContractError(
            f"{label} must contain exactly {exact_count} rows"
        )
    rows: list[Mapping[str, object]] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping) or set(row) != {
            "path",
            "size_bytes",
            "sha256",
        }:
            raise Amendment6EnvironmentContractError(
                f"{label}[{index}] keys mismatch"
            )
        relative = row["path"]
        if (
            type(relative) is not str
            or not relative
            or Path(relative).is_absolute()
        ):
            raise Amendment6EnvironmentContractError(
                f"{label}[{index}] path is invalid"
            )
        size = row["size_bytes"]
        if type(size) is not int or size < 0:
            raise Amendment6EnvironmentContractError(
                f"{label}[{index}] size is invalid"
            )
        _validate_sha256(row["sha256"], label=f"{label}[{index}] SHA-256")
        rows.append(row)
    paths = [str(row["path"]) for row in rows]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise Amendment6EnvironmentContractError(
            f"{label} paths must be sorted and unique"
        )
    return rows


def validate_amendment6_metadrive_installation_ledger(
    value: Mapping[str, object],
) -> dict[str, object]:
    """Validate canonical structure; physical equality uses a fresh rebuild."""

    if not isinstance(value, Mapping):
        raise TypeError("A6 MetaDrive installation ledger must be a mapping")
    expected_keys = {
        "schema",
        "metadrive_distribution",
        "metadrive_version",
        "package_file_count",
        "package_files",
        "distribution_recorded_package_paths",
        "unrecorded_package_paths",
        "distribution_metadata_files",
        "physics_dependency_distributions",
        "logical_sha256",
    }
    if set(value) != expected_keys:
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive installation-ledger keys mismatch"
        )
    if value["schema"] != AMENDMENT6_METADRIVE_INSTALLATION_LEDGER_SCHEMA:
        raise Amendment6EnvironmentContractError(
            "unsupported A6 MetaDrive installation-ledger schema"
        )
    declared = _validate_sha256(
        value["logical_sha256"],
        label="A6 MetaDrive installation-ledger digest",
    )
    unhashed = dict(value)
    unhashed.pop("logical_sha256")
    if _canonical_sha256(unhashed) != declared:
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive installation ledger is non-canonical or tampered"
        )
    if value["metadrive_distribution"] != AMENDMENT6_METADRIVE_DISTRIBUTION or (
        value["metadrive_version"] != AMENDMENT6_METADRIVE_VERSION
    ):
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive installation-ledger distribution identity mismatch"
        )
    package_files = _validate_file_identity_rows(
        value["package_files"],
        label="A6 MetaDrive package files",
    )
    if type(value["package_file_count"]) is not int or (
        value["package_file_count"] != len(package_files)
    ):
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive installation-ledger file count mismatch"
        )
    recorded_paths = value["distribution_recorded_package_paths"]
    unrecorded_paths = value["unrecorded_package_paths"]
    for label, paths in (
        ("distribution-recorded", recorded_paths),
        ("unrecorded", unrecorded_paths),
    ):
        if type(paths) is not list or any(
            type(path) is not str or not path.startswith("metadrive/")
            for path in paths
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 MetaDrive {label} path ledger is invalid"
            )
        if paths != sorted(paths) or len(paths) != len(set(paths)):
            raise Amendment6EnvironmentContractError(
                f"A6 MetaDrive {label} paths must be sorted and unique"
            )
    recorded_path_list = cast(list[str], recorded_paths)
    unrecorded_path_list = cast(list[str], unrecorded_paths)
    if set(recorded_path_list).intersection(unrecorded_path_list) or (
        set(recorded_path_list).union(unrecorded_path_list)
        != {str(row["path"]) for row in package_files}
    ):
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive package path membership is inconsistent"
        )
    metadata_rows = _validate_file_identity_rows(
        value["distribution_metadata_files"],
        label="A6 MetaDrive distribution metadata",
        exact_count=2,
    )
    metadata_paths = [str(row["path"]) for row in metadata_rows]
    if not any(path.endswith(".dist-info/METADATA") for path in metadata_paths) or (
        not any(path.endswith(".dist-info/RECORD") for path in metadata_paths)
    ):
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive distribution metadata lacks METADATA or RECORD"
        )
    dependencies = value["physics_dependency_distributions"]
    if type(dependencies) is not list or len(dependencies) != len(
        _PHYSICS_DEPENDENCY_VERSIONS
    ):
        raise Amendment6EnvironmentContractError(
            "A6 physics dependency ledger has the wrong cardinality"
        )
    observed_names: list[str] = []
    for index, dependency in enumerate(dependencies):
        if not isinstance(dependency, Mapping) or set(dependency) != {
            "distribution",
            "version",
            "distribution_file_count",
            "distribution_files",
            "metadata_files",
        }:
            raise Amendment6EnvironmentContractError(
                f"A6 physics dependency row {index} keys mismatch"
            )
        name = dependency["distribution"]
        if type(name) is not str or name not in _PHYSICS_DEPENDENCY_VERSIONS:
            raise Amendment6EnvironmentContractError(
                f"A6 physics dependency row {index} name is invalid"
            )
        if dependency["version"] != _PHYSICS_DEPENDENCY_VERSIONS[name]:
            raise Amendment6EnvironmentContractError(
                f"A6 physics dependency {name!r} version mismatch"
            )
        dependency_files = _validate_file_identity_rows(
            dependency["distribution_files"],
            label=f"A6 physics dependency {name} files",
        )
        if type(dependency["distribution_file_count"]) is not int or (
            dependency["distribution_file_count"] != len(dependency_files)
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 physics dependency {name!r} file count mismatch"
            )
        dependency_metadata = _validate_file_identity_rows(
            dependency["metadata_files"],
            label=f"A6 physics dependency {name} metadata",
            exact_count=2,
        )
        dependency_metadata_paths = [
            str(row["path"]) for row in dependency_metadata
        ]
        if not any(
            path.endswith(".dist-info/METADATA")
            for path in dependency_metadata_paths
        ) or not any(
            path.endswith(".dist-info/RECORD")
            for path in dependency_metadata_paths
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 physics dependency {name!r} lacks METADATA or RECORD"
            )
        observed_names.append(name)
    if observed_names != list(_PHYSICS_DEPENDENCY_VERSIONS):
        raise Amendment6EnvironmentContractError(
            "A6 physics dependency rows are missing, duplicated, or reordered"
        )
    return dict(value)


def validate_amendment6_runtime_import_resolution(
    *,
    scenario_env_class: object,
    navigation_class: object,
    policy_class: object,
    profile: str,
    metadrive_installation_ledger: Mapping[str, object],
) -> dict[str, object]:
    """Bind actual imported objects to files in the physical distribution ledger.

    Distribution metadata alone is insufficient when ``PYTHONPATH`` can shadow
    an installed package.  This construction-boundary check inspects the
    objects that will actually execute and rejects any critical MetaDrive or
    dependency import outside the byte-hashed distribution roots.
    """

    selected_profile = _profile(profile)
    ledger = validate_amendment6_metadrive_installation_ledger(
        metadrive_installation_ledger
    )
    current = build_amendment6_metadrive_installation_ledger()
    if ledger != current:
        raise Amendment6EnvironmentContractError(
            "A6 runtime imports do not bind the current installation ledger"
        )
    metadrive_distribution = package_distribution(
        AMENDMENT6_METADRIVE_DISTRIBUTION
    )
    package_root = Path(
        str(metadrive_distribution.locate_file("metadrive"))
    ).resolve(strict=True)
    package_rows = {
        str(row["path"]): row
        for row in cast(list[Mapping[str, object]], ledger["package_files"])
    }

    def imported_symbol(identity: str, *, label: str) -> object:
        module_name, separator, qualname = identity.partition(":")
        if not separator or not module_name or not qualname:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} identity is malformed"
            )
        try:
            resolved: object = importlib.import_module(module_name)
            for component in qualname.split("."):
                resolved = getattr(resolved, component)
        except (ImportError, AttributeError) as error:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} is not exported by its declared module"
            ) from error
        return resolved

    def metadrive_object(
        value: object,
        *,
        label: str,
        expected_identity: str,
    ) -> dict[str, object]:
        if _symbol_identity(value, label=label) != expected_identity:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} symbol identity mismatch"
            )
        if imported_symbol(expected_identity, label=label) is not value:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} object is not the declared module export"
            )
        try:
            source = Path(inspect.getfile(cast(Any, value))).resolve(strict=True)
        except (OSError, TypeError) as error:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} has no physical source file"
            ) from error
        if package_root not in source.parents:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} is shadowing the MetaDrive distribution"
            )
        relative = "metadrive/" + source.relative_to(package_root).as_posix()
        row = package_rows.get(relative)
        if row is None or row["sha256"] != file_sha256(source):
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} source is absent from the installation ledger"
            )
        runtime_fingerprint = _runtime_class_fingerprint(value)
        clean_fingerprint = _clean_runtime_class_fingerprint(
            expected_identity,
            str(source),
            cast(str, row["sha256"]),
            cast(str, ledger["logical_sha256"]),
        )
        if runtime_fingerprint != clean_fingerprint:
            difference = "unknown"
            if runtime_fingerprint.get("metaclass_identity") != (
                clean_fingerprint.get("metaclass_identity")
            ):
                difference = "metaclass identity"
            else:
                runtime_mro = cast(
                    list[Mapping[str, object]],
                    runtime_fingerprint.get("mro", []),
                )
                clean_mro = cast(
                    list[Mapping[str, object]],
                    clean_fingerprint.get("mro", []),
                )
                if len(runtime_mro) != len(clean_mro):
                    difference = "MRO length"
                for runtime_row, clean_row in zip(
                    runtime_mro,
                    clean_mro,
                    strict=False,
                ):
                    if runtime_row == clean_row:
                        continue
                    runtime_methods = cast(
                        Mapping[str, object], runtime_row["methods"]
                    )
                    clean_methods = cast(
                        Mapping[str, object], clean_row["methods"]
                    )
                    for method_name in sorted(
                        set(runtime_methods) | set(clean_methods)
                    ):
                        if runtime_methods.get(method_name) != (
                            clean_methods.get(method_name)
                        ):
                            difference = (
                                f"method {runtime_row['identity']}:"
                                f"{method_name}"
                            )
                            break
                    else:
                        difference = f"class row {runtime_row['identity']}"
                        break
            raise Amendment6EnvironmentContractError(
                f"A6 runtime {label} class code differs from a clean import: "
                f"{runtime_fingerprint['logical_sha256']} != "
                f"{clean_fingerprint.get('logical_sha256')} ({difference})"
            )
        return {
            "identity": expected_identity,
            "source_path": str(source),
            "ledger_path": relative,
            "source_sha256": row["sha256"],
            "runtime_class_fingerprint": runtime_fingerprint,
        }

    critical = {
        "scenario_env": metadrive_object(
            scenario_env_class,
            label="ScenarioEnv",
            expected_identity="metadrive.envs.scenario_env:ScenarioEnv",
        ),
        "trajectory_navigation": metadrive_object(
            navigation_class,
            label="TrajectoryNavigation",
            expected_identity=(
                "metadrive.component.navigation_module.trajectory_navigation:"
                "TrajectoryNavigation"
            ),
        ),
        "config_class": metadrive_object(
            getattr(
                importlib.import_module("metadrive.utils.config"),
                "Config",
            ),
            label="Config",
            expected_identity="metadrive.utils.config:Config",
        ),
    }
    if selected_profile == "training":
        critical["agent_policy"] = metadrive_object(
            policy_class,
            label="EnvInputPolicy",
            expected_identity="metadrive.policy.env_input_policy:EnvInputPolicy",
        )
        external_policy: dict[str, object] | None = None
    else:
        external_identity = _symbol_identity(
            policy_class,
            label="A6 evaluation policy",
        )
        if (
            imported_symbol(
                external_identity,
                label="A6 evaluation policy",
            )
            is not policy_class
        ):
            raise Amendment6EnvironmentContractError(
                "A6 evaluation policy object is not its declared module export"
            )
        try:
            external_source = Path(
                inspect.getfile(cast(Any, policy_class))
            ).resolve(strict=True)
        except (OSError, TypeError) as error:
            raise Amendment6EnvironmentContractError(
                "A6 evaluation policy has no physical source file"
            ) from error
        external_policy = {
            "identity": external_identity,
            "source_path": str(external_source),
            "source_sha256": file_sha256(external_source),
            "runtime_class_fingerprint": _runtime_class_fingerprint(
                policy_class
            ),
        }
        clean_external = _clean_runtime_class_fingerprint(
            external_identity,
            str(external_source),
            cast(str, external_policy["source_sha256"]),
            cast(str, ledger["logical_sha256"]),
        )
        if external_policy["runtime_class_fingerprint"] != clean_external:
            raise Amendment6EnvironmentContractError(
                "A6 evaluation policy class code differs from a clean import"
            )

    dependency_rows = {
        str(row["distribution"]): row
        for row in cast(
            list[Mapping[str, object]],
            ledger["physics_dependency_distributions"],
        )
    }
    dependencies: dict[str, dict[str, object]] = {}
    for name in _PHYSICS_DEPENDENCY_VERSIONS:
        module = importlib.import_module(name)
        module_file_value = getattr(module, "__file__", None)
        if type(module_file_value) is not str:
            raise Amendment6EnvironmentContractError(
                f"A6 runtime dependency {name!r} has no physical module file"
            )
        module_file = Path(module_file_value).resolve(strict=True)
        distribution = package_distribution(name)
        distribution_root = Path(
            str(distribution.locate_file(""))
        ).resolve(strict=True)
        package_path = Path(str(distribution.locate_file(name))).resolve(strict=True)
        if module_file != package_path / "__init__.py" or (
            package_path not in module_file.parents
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 runtime dependency {name!r} is shadowing its distribution"
            )
        relative = module_file.relative_to(distribution_root).as_posix()
        recorded = {
            str(row["path"]): row
            for row in cast(
                list[Mapping[str, object]],
                dependency_rows[name]["distribution_files"],
            )
        }.get(relative)
        if recorded is None or recorded["sha256"] != file_sha256(module_file):
            raise Amendment6EnvironmentContractError(
                f"A6 runtime dependency {name!r} import is not ledger-bound"
            )
        dependencies[name] = {
            "module_file": str(module_file),
            "ledger_path": relative,
            "source_sha256": recorded["sha256"],
        }

    payload: dict[str, object] = {
        "schema": AMENDMENT6_RUNTIME_IMPORT_RESOLUTION_SCHEMA,
        "profile": selected_profile,
        "python_executable": str(Path(sys.executable).resolve(strict=True)),
        "metadrive_installation_ledger_sha256": ledger["logical_sha256"],
        "critical_metadrive_imports": critical,
        "external_policy_import": external_policy,
        "physics_dependency_imports": dependencies,
    }
    payload["logical_sha256"] = _canonical_sha256(payload)
    return validate_amendment6_runtime_import_resolution_receipt(
        payload,
        profile=selected_profile,
        policy_identity=(
            None
            if selected_profile == "training"
            else _symbol_identity(policy_class, label="A6 evaluation policy")
        ),
        metadrive_installation_ledger=ledger,
    )


def validate_amendment6_runtime_import_resolution_receipt(
    value: Mapping[str, object],
    *,
    profile: str,
    policy_identity: str | None,
    metadrive_installation_ledger: Mapping[str, object],
) -> dict[str, object]:
    """Validate the serializable, construction-time import-resolution receipt.

    This is intentionally stricter than distribution-version checking: every
    critical imported source must still exist at the recorded path, match the
    byte ledger, and agree with the selected A6 profile.  The receipt can
    therefore be carried transitively by the environment-instance digest.
    """

    selected_profile = _profile(profile)
    if not isinstance(value, Mapping):
        raise TypeError("A6 runtime import-resolution receipt must be a mapping")
    expected_keys = {
        "schema",
        "profile",
        "python_executable",
        "metadrive_installation_ledger_sha256",
        "critical_metadrive_imports",
        "external_policy_import",
        "physics_dependency_imports",
        "logical_sha256",
    }
    if set(value) != expected_keys:
        raise Amendment6EnvironmentContractError(
            "A6 runtime import-resolution receipt keys mismatch"
        )
    if value["schema"] != AMENDMENT6_RUNTIME_IMPORT_RESOLUTION_SCHEMA:
        raise Amendment6EnvironmentContractError(
            "unsupported A6 runtime import-resolution schema"
        )
    if value["profile"] != selected_profile:
        raise Amendment6EnvironmentContractError(
            "A6 runtime import-resolution profile mismatch"
        )
    expected_python = str(Path(sys.executable).resolve(strict=True))
    if value["python_executable"] != expected_python:
        raise Amendment6EnvironmentContractError(
            "A6 runtime import-resolution Python executable mismatch"
        )
    ledger = validate_amendment6_metadrive_installation_ledger(
        metadrive_installation_ledger
    )
    current = build_amendment6_metadrive_installation_ledger()
    if ledger != current or (
        value["metadrive_installation_ledger_sha256"]
        != ledger["logical_sha256"]
    ):
        raise Amendment6EnvironmentContractError(
            "A6 runtime import-resolution installation ledger mismatch"
        )
    unhashed = dict(value)
    supplied_sha = unhashed.pop("logical_sha256")
    _validate_sha256(
        supplied_sha,
        label="A6 runtime import-resolution logical_sha256",
    )
    if _canonical_sha256(unhashed) != supplied_sha:
        raise Amendment6EnvironmentContractError(
            "A6 runtime import-resolution receipt is non-canonical or tampered"
        )

    metadrive_distribution = package_distribution(
        AMENDMENT6_METADRIVE_DISTRIBUTION
    )
    package_root = Path(
        str(metadrive_distribution.locate_file("metadrive"))
    ).resolve(strict=True)
    package_rows = {
        str(row["path"]): row
        for row in cast(list[Mapping[str, object]], ledger["package_files"])
    }
    critical = value["critical_metadrive_imports"]
    if not isinstance(critical, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 critical MetaDrive import receipt is invalid"
        )
    expected_critical = {
        "scenario_env": "metadrive.envs.scenario_env:ScenarioEnv",
        "trajectory_navigation": (
            "metadrive.component.navigation_module.trajectory_navigation:"
            "TrajectoryNavigation"
        ),
        "config_class": "metadrive.utils.config:Config",
    }
    if selected_profile == "training":
        expected_critical["agent_policy"] = (
            "metadrive.policy.env_input_policy:EnvInputPolicy"
        )
    if set(critical) != set(expected_critical):
        raise Amendment6EnvironmentContractError(
            "A6 critical MetaDrive import set mismatch"
        )
    for label, identity in expected_critical.items():
        row = critical[label]
        if not isinstance(row, Mapping) or set(row) != {
            "identity",
            "source_path",
            "ledger_path",
            "source_sha256",
            "runtime_class_fingerprint",
        }:
            raise Amendment6EnvironmentContractError(
                f"A6 critical import {label!r} receipt keys mismatch"
            )
        ledger_path = row["ledger_path"]
        if type(ledger_path) is not str or not ledger_path.startswith("metadrive/"):
            raise Amendment6EnvironmentContractError(
                f"A6 critical import {label!r} ledger path is invalid"
            )
        recorded = package_rows.get(ledger_path)
        expected_source = (
            package_root / ledger_path.removeprefix("metadrive/")
        ).resolve(strict=True)
        if (
            row["identity"] != identity
            or row["source_path"] != str(expected_source)
            or recorded is None
            or row["source_sha256"] != recorded["sha256"]
            or file_sha256(expected_source) != recorded["sha256"]
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 critical import {label!r} is not physically ledger-bound"
            )
        clean_fingerprint = _clean_runtime_class_fingerprint(
            identity,
            str(expected_source),
            cast(str, recorded["sha256"]),
            cast(str, ledger["logical_sha256"]),
        )
        if row["runtime_class_fingerprint"] != clean_fingerprint:
            raise Amendment6EnvironmentContractError(
                f"A6 critical import {label!r} runtime fingerprint mismatch"
            )

    external = value["external_policy_import"]
    if selected_profile == "training":
        if external is not None or policy_identity is not None:
            raise Amendment6EnvironmentContractError(
                "A6 training import receipt must not contain an external policy"
            )
    else:
        if type(policy_identity) is not str or not policy_identity:
            raise Amendment6EnvironmentContractError(
                "A6 evaluation import receipt requires a policy identity"
            )
        if not isinstance(external, Mapping) or set(external) != {
            "identity",
            "source_path",
            "source_sha256",
            "runtime_class_fingerprint",
        }:
            raise Amendment6EnvironmentContractError(
                "A6 external policy import receipt keys mismatch"
            )
        source_value = external["source_path"]
        if type(source_value) is not str:
            raise Amendment6EnvironmentContractError(
                "A6 external policy source path is invalid"
            )
        source = Path(source_value).resolve(strict=True)
        if (
            external["identity"] != policy_identity
            or external["source_path"] != str(source)
            or external["source_sha256"] != file_sha256(source)
        ):
            raise Amendment6EnvironmentContractError(
                "A6 external policy import is not physically bound"
            )
        if external["runtime_class_fingerprint"] != (
            _clean_runtime_class_fingerprint(
                policy_identity,
                str(source),
                cast(str, external["source_sha256"]),
                cast(str, ledger["logical_sha256"]),
            )
        ):
            raise Amendment6EnvironmentContractError(
                "A6 external policy runtime fingerprint mismatch"
            )

    dependencies = value["physics_dependency_imports"]
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(
        _PHYSICS_DEPENDENCY_VERSIONS
    ):
        raise Amendment6EnvironmentContractError(
            "A6 runtime physics dependency import set mismatch"
        )
    dependency_ledgers = {
        str(row["distribution"]): row
        for row in cast(
            list[Mapping[str, object]],
            ledger["physics_dependency_distributions"],
        )
    }
    for name in _PHYSICS_DEPENDENCY_VERSIONS:
        row = dependencies[name]
        if not isinstance(row, Mapping) or set(row) != {
            "module_file",
            "ledger_path",
            "source_sha256",
        }:
            raise Amendment6EnvironmentContractError(
                f"A6 dependency import {name!r} receipt keys mismatch"
            )
        module_value = row["module_file"]
        ledger_path = row["ledger_path"]
        if type(module_value) is not str or type(ledger_path) is not str:
            raise Amendment6EnvironmentContractError(
                f"A6 dependency import {name!r} path is invalid"
            )
        module_file = Path(module_value).resolve(strict=True)
        distribution = package_distribution(name)
        distribution_root = Path(
            str(distribution.locate_file(""))
        ).resolve(strict=True)
        expected_module = Path(
            str(distribution.locate_file(name))
        ).resolve(strict=True) / "__init__.py"
        recorded_files = {
            str(item["path"]): item
            for item in cast(
                list[Mapping[str, object]],
                dependency_ledgers[name]["distribution_files"],
            )
        }
        recorded = recorded_files.get(ledger_path)
        if (
            module_file != expected_module
            or ledger_path != module_file.relative_to(distribution_root).as_posix()
            or recorded is None
            or row["source_sha256"] != recorded["sha256"]
            or file_sha256(module_file) != recorded["sha256"]
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 dependency import {name!r} is not physically ledger-bound"
            )
    return dict(value)


def _profile(value: object) -> str:
    if type(value) is not str or value not in _PROFILES:
        raise ValueError("A6 environment profile must be training or evaluation")
    return value


def _same_typed_value(actual: object, expected: object) -> bool:
    if expected is None:
        return actual is None
    if type(expected) is bool:
        return type(actual) is bool and actual is expected
    if type(expected) is int:
        return type(actual) is int and actual == expected
    if type(expected) is float:
        return type(actual) is float and actual == expected
    if type(expected) is str:
        return type(actual) is str and actual == expected
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _same_typed_value(actual[key], value)
            for key, value in expected.items()
        )
    raise TypeError("unsupported static A6 environment contract value")


def _symbol_identity(value: object, *, label: str) -> str:
    module = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    if (
        type(module) is not str
        or not module
        or type(qualname) is not str
        or not qualname
        or "<locals>" in qualname
    ):
        raise Amendment6EnvironmentContractError(
            f"{label} must expose a stable module:qualname identity"
        )
    return f"{module}:{qualname}"


def snapshot_amendment6_environment_config(config: object) -> dict[str, Any]:
    """Return a detached native dictionary from dict or MetaDrive ``Config``.

    Production environments expose ``metadrive.utils.config.Config`` rather
    than ``collections.abc.Mapping``.  Only that exact installed class is
    accepted; arbitrary duck-typed ``get_dict`` objects are rejected.
    """

    if isinstance(config, Mapping):
        snapshot: object = deepcopy(dict(config))
    else:
        try:
            module = importlib.import_module("metadrive.utils.config")
            config_class = getattr(module, "Config")
        except (ImportError, AttributeError) as error:
            raise Amendment6EnvironmentContractError(
                "MetaDrive Config class is unavailable"
            ) from error
        if type(config) is not config_class:
            raise TypeError(
                "A6 MetaDrive config must be a mapping or the exact installed Config"
            )
        getter = getattr(config, "get_dict", None)
        if not callable(getter):
            raise Amendment6EnvironmentContractError(
                "A6 MetaDrive Config lacks get_dict()"
            )
        snapshot = getter()
    if type(snapshot) is not dict or any(
        type(key) is not str for key in snapshot
    ):
        raise Amendment6EnvironmentContractError(
            "A6 MetaDrive config snapshot must be a string-keyed native dict"
        )
    return deepcopy(cast(dict[str, Any], snapshot))


def _project_scene_scoped_environment_config(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Mask only the five fields MetaDrive legally derives during reset."""

    projected = deepcopy(dict(config))
    agent_configs = projected.get("agent_configs")
    if agent_configs is None:
        agent_configs = {}
    if not isinstance(agent_configs, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 config requires agent_configs for reset-scoped projection"
        )
    projected_agents = deepcopy(dict(agent_configs))
    default_agent = projected_agents.get("default_agent")
    if default_agent is None:
        default_agent = {}
    if not isinstance(default_agent, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 config requires agent_configs.default_agent"
        )
    projected_default = deepcopy(dict(default_agent))
    for key in _SCENE_SCOPED_AGENT_CONFIG_KEYS:
        projected_default.pop(key, None)
    projected_default["worldflowtest_scene_scoped_fields"] = {
        "contract": _SCENE_SCOPED_AGENT_CONFIG_MARKER,
        "keys": list(_SCENE_SCOPED_AGENT_CONFIG_KEYS),
    }
    projected_agents["default_agent"] = projected_default
    projected["agent_configs"] = projected_agents
    return projected


def _scene_scoped_agent_config(config: Mapping[str, Any]) -> dict[str, object]:
    agent_configs = config.get("agent_configs")
    if not isinstance(agent_configs, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 reset config lacks agent_configs"
        )
    default_agent = agent_configs.get("default_agent")
    if not isinstance(default_agent, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 reset config lacks agent_configs.default_agent"
        )
    missing = [
        key for key in _SCENE_SCOPED_AGENT_CONFIG_KEYS if key not in default_agent
    ]
    if missing:
        raise Amendment6EnvironmentContractError(
            f"A6 reset config lacks scene-scoped fields: {missing}"
        )
    return {key: default_agent[key] for key in _SCENE_SCOPED_AGENT_CONFIG_KEYS}


def _require_runtime_bindings(
    config: Mapping[str, Any],
    *,
    profile: str,
    policy_identity: str | None,
) -> None:
    directory = config.get("data_directory")
    if type(directory) is not str or not directory.strip():
        raise Amendment6EnvironmentContractError(
            "A6 data_directory must be a non-empty string"
        )
    if type(config.get("start_scenario_index")) is not int or (
        config["start_scenario_index"] != 0
    ):
        raise Amendment6EnvironmentContractError(
            "A6 start_scenario_index must be integer zero"
        )
    count = config.get("num_scenarios")
    if type(count) is not int or count < 1:
        raise Amendment6EnvironmentContractError(
            "A6 num_scenarios must be a positive integer"
        )
    horizon = config.get("horizon")
    if profile == "training":
        if type(horizon) is not int or horizon < 1:
            raise Amendment6EnvironmentContractError(
                "A6 training horizon must be a positive integer"
            )
    elif horizon is not None:
        raise Amendment6EnvironmentContractError(
            "A6 evaluation MetaDrive horizon must be None; the frozen evaluator "
            "owns its transition horizon"
        )
    observed_policy = _symbol_identity(
        config.get("agent_policy"),
        label="A6 agent_policy",
    )
    if profile == "training":
        expected_policy = "metadrive.policy.env_input_policy:EnvInputPolicy"
    else:
        if type(policy_identity) is not str or not policy_identity:
            raise Amendment6EnvironmentContractError(
                "A6 evaluation requires an externally pinned policy identity"
            )
        expected_policy = policy_identity
    if observed_policy != expected_policy:
        raise Amendment6EnvironmentContractError(
            "A6 agent_policy identity mismatch: "
            f"expected {expected_policy}, got {observed_policy}"
        )

    navigation = config["vehicle_config"].get("navigation_module")
    if _symbol_identity(
        navigation,
        label="A6 vehicle navigation_module",
    ) != (
        "metadrive.component.navigation_module.trajectory_navigation:"
        "TrajectoryNavigation"
    ):
        raise Amendment6EnvironmentContractError(
            "A6 vehicle navigation_module must be TrajectoryNavigation"
        )


def validate_amendment6_environment_config(
    config: object,
    *,
    profile: str,
    policy_identity: str | None = None,
) -> str:
    """Strictly validate a prepared or merged MetaDrive configuration.

    The return value is the canonical contract digest.  Validation is intended
    before construction and is repeated before every reset/step so mutation of
    ``environment.config`` fails closed.
    """

    selected_profile = _profile(profile)
    config_snapshot = snapshot_amendment6_environment_config(config)
    for key, expected in _COMMON_FIXED_CONFIG.items():
        if key not in config_snapshot or not _same_typed_value(
            config_snapshot[key], expected
        ):
            raise Amendment6EnvironmentContractError(
                f"A6 MetaDrive config mismatch for {key}: expected {expected!r}"
            )
    vehicle = config_snapshot.get("vehicle_config")
    if not isinstance(vehicle, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 vehicle_config must be a mapping"
        )
    for key, expected in _COMMON_FIXED_VEHICLE_CONFIG.items():
        if key not in vehicle or not _same_typed_value(vehicle[key], expected):
            raise Amendment6EnvironmentContractError(
                "A6 MetaDrive vehicle_config mismatch for "
                f"{key}: expected {expected!r}"
            )
    _require_runtime_bindings(
        config_snapshot,
        profile=selected_profile,
        policy_identity=policy_identity,
    )
    return AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256


def prepare_amendment6_environment_config(
    config: Mapping[str, Any],
    *,
    profile: str,
    policy_identity: str | None = None,
) -> dict[str, Any]:
    """Inject the exact static contract, rejecting every conflicting value.

    This function operates on a detached copy.  A caller can therefore invoke
    it before ``ScenarioEnv(...)`` without mutating the historical config path.
    """

    selected_profile = _profile(profile)
    if not isinstance(config, Mapping):
        raise TypeError("A6 MetaDrive config must be a mapping")
    prepared = dict(config)
    for key, expected in _COMMON_FIXED_CONFIG.items():
        if key in prepared and not _same_typed_value(prepared[key], expected):
            raise Amendment6EnvironmentContractError(
                f"A6 MetaDrive config conflicts with {key}={expected!r}"
            )
        prepared[key] = expected
    vehicle_value = prepared.get("vehicle_config", {})
    if not isinstance(vehicle_value, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 vehicle_config must be a mapping"
        )
    vehicle = dict(vehicle_value)
    for key, expected in _COMMON_FIXED_VEHICLE_CONFIG.items():
        if key in vehicle and not _same_typed_value(vehicle[key], expected):
            raise Amendment6EnvironmentContractError(
                f"A6 vehicle_config conflicts with {key}={expected!r}"
            )
        if isinstance(expected, Mapping):
            existing_nested = vehicle.get(key, {})
            if not isinstance(existing_nested, Mapping):
                raise Amendment6EnvironmentContractError(
                    f"A6 vehicle_config.{key} must be a mapping"
                )
            nested = dict(existing_nested)
            for nested_key, nested_expected in expected.items():
                nested[nested_key] = nested_expected
            vehicle[key] = nested
        else:
            vehicle[key] = expected
    prepared["vehicle_config"] = vehicle
    if selected_profile == "evaluation":
        if "horizon" in prepared and prepared["horizon"] is not None:
            raise Amendment6EnvironmentContractError(
                "A6 evaluation config conflicts with horizon=None"
            )
        prepared["horizon"] = None
    validate_amendment6_environment_config(
        prepared,
        profile=selected_profile,
        policy_identity=policy_identity,
    )
    return prepared


def _normalize_resolved_config(value: object, *, path: str) -> object:
    """Normalize a full merged config without ``repr`` or scalar coercion."""

    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise Amendment6EnvironmentContractError(
                f"non-finite resolved config scalar at {path}"
            )
        return {"float_hex": value.hex()}
    if isinstance(value, np.generic):
        if np.issubdtype(value.dtype, np.floating) and not bool(np.isfinite(value)):
            raise Amendment6EnvironmentContractError(
                f"non-finite NumPy resolved config scalar at {path}"
            )
        return {
            "numpy_scalar": {
                "dtype": value.dtype.str,
                "bytes_hex": value.tobytes().hex(),
            }
        }
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise Amendment6EnvironmentContractError(
                f"object-dtype resolved config array at {path}"
            )
        if np.issubdtype(value.dtype, np.floating) and not bool(
            np.isfinite(value).all()
        ):
            raise Amendment6EnvironmentContractError(
                f"non-finite resolved config array at {path}"
            )
        contiguous = np.ascontiguousarray(value)
        return {
            "numpy_array": {
                "dtype": contiguous.dtype.str,
                "shape": list(contiguous.shape),
                "bytes_hex": contiguous.tobytes(order="C").hex(),
            }
        }
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        raw_keys = list(value)
        if any(type(key) is not str for key in raw_keys):
            raise Amendment6EnvironmentContractError(
                f"non-string resolved config key at {path}"
            )
        for key in sorted(cast(list[str], raw_keys)):
            normalized[key] = _normalize_resolved_config(
                value[key],
                path=f"{path}.{key}",
            )
        return {"mapping": normalized}
    if type(value) is list:
        return {
            "list": [
                _normalize_resolved_config(item, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        }
    if type(value) is tuple:
        return {
            "tuple": [
                _normalize_resolved_config(item, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        }
    if inspect.isclass(value) or inspect.isfunction(value) or inspect.isbuiltin(value):
        return {"symbol": _symbol_identity(value, label=path)}
    raise Amendment6EnvironmentContractError(
        f"unsupported stateful resolved-config object at {path}"
    )


def project_amendment6_runtime_view_identity(
    view: Mapping[str, object],
    *,
    view_directory: str | Path,
) -> dict[str, object]:
    """Project a verified runtime-view manifest into the exact A6 identity."""

    keys = (
        "split",
        "role",
        "catalog_sha256",
        "source_split_manifest_sha256",
        "view_manifest_sha256",
        "scene_id_set_sha256",
        "dataset_summary_sha256",
        "dataset_mapping_sha256",
        "count_prepared_files",
        "count_unique",
    )
    if not isinstance(view, Mapping):
        raise TypeError("A6 runtime view must be a mapping")
    missing = [key for key in keys if key not in view]
    if missing:
        raise Amendment6EnvironmentContractError(
            f"A6 runtime view identity is incomplete: {missing}"
        )
    return {
        **{key: view[key] for key in keys},
        "data_directory": str(Path(view_directory).expanduser().resolve()),
    }


def load_and_project_amendment6_runtime_view_identity(
    view_directory: str | Path,
    *,
    profile: str,
) -> dict[str, object]:
    """Physically verify a runtime view before binding an A6 environment.

    The persisted identity remains relocatable metadata, but construction may
    obtain it only by hashing the manifest, summary/mapping files and every
    mapped raw scenario through the canonical runtime-view loader.
    """

    selected_profile = _profile(profile)
    expected_split = "train" if selected_profile == "training" else "val"
    expected_role = "ppo_training" if selected_profile == "training" else "kill_gate"
    try:
        from ..data.metadrive_runtime import load_runtime_view

        view = load_runtime_view(
            view_directory,
            expected_split=expected_split,
            verify_files=True,
        )
    except (OSError, TypeError, ValueError) as error:
        raise Amendment6EnvironmentContractError(
            "A6 runtime view failed physical verification"
        ) from error
    if view.get("role") != expected_role:
        raise Amendment6EnvironmentContractError(
            f"A6 {selected_profile} runtime view requires role={expected_role}"
        )
    identity = project_amendment6_runtime_view_identity(
        view,
        view_directory=view_directory,
    )
    return _validated_runtime_view_identity(
        identity,
        profile=selected_profile,
        config_directory=identity["data_directory"],
        num_scenarios=identity["count_unique"],
    )


def _validated_runtime_view_identity(
    value: Mapping[str, object],
    *,
    profile: str,
    config_directory: object,
    num_scenarios: object,
) -> dict[str, object]:
    expected_keys = {
        "split",
        "role",
        "data_directory",
        "catalog_sha256",
        "source_split_manifest_sha256",
        "view_manifest_sha256",
        "scene_id_set_sha256",
        "dataset_summary_sha256",
        "dataset_mapping_sha256",
        "count_prepared_files",
        "count_unique",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view identity keys mismatch"
        )
    split = value["split"]
    if type(split) is not str or not split:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view split must be a non-empty string"
        )
    role = value["role"]
    if type(role) is not str or not role:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view role must be a non-empty string"
        )
    if profile == "training" and (split != "train" or role != "ppo_training"):
        raise Amendment6EnvironmentContractError(
            "A6 training environment requires the train/ppo_training view"
        )
    if profile == "evaluation" and (split != "val" or role != "kill_gate"):
        raise Amendment6EnvironmentContractError(
            "A6 evaluation environment requires the val/kill_gate view"
        )
    directory = value["data_directory"]
    if type(directory) is not str or not directory:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view data_directory must be a non-empty canonical path"
        )
    canonical_directory = str(Path(directory).expanduser().resolve())
    if directory != canonical_directory or type(config_directory) is not str or (
        canonical_directory
        != str(Path(config_directory).expanduser().resolve())
    ):
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view data_directory disagrees with resolved config"
        )
    count = value["count_unique"]
    if type(count) is not int or count < 1 or count != num_scenarios:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view count does not match num_scenarios"
        )
    prepared_count = value["count_prepared_files"]
    if type(prepared_count) is not int or prepared_count < count:
        raise Amendment6EnvironmentContractError(
            "A6 runtime-view prepared-file count is invalid"
        )
    for key in expected_keys - {
        "split",
        "role",
        "data_directory",
        "count_prepared_files",
        "count_unique",
    }:
        _validate_sha256(value[key], label=f"A6 runtime-view {key}")
    return dict(value)


def _normalized_mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != {"mapping"} or not isinstance(
        value["mapping"], Mapping
    ):
        raise Amendment6EnvironmentContractError(
            f"{label} must be a normalized mapping"
        )
    mapping = value["mapping"]
    if any(type(key) is not str for key in mapping):
        raise Amendment6EnvironmentContractError(
            f"{label} contains a non-string key"
        )
    return mapping


def _require_normalized_config_value(
    mapping: Mapping[str, object],
    key: str,
    expected: object,
    *,
    path: str,
) -> None:
    if key not in mapping or mapping[key] != _normalize_resolved_config(
        expected,
        path=f"{path}.{key}",
    ):
        raise Amendment6EnvironmentContractError(
            f"A6 environment-instance resolved config mismatch for {path}.{key}"
        )


def build_amendment6_environment_instance_binding(
    config: object,
    *,
    profile: str,
    runtime_view_identity: Mapping[str, object],
    runtime_import_resolution: Mapping[str, object],
    policy_identity: str | None = None,
    metadrive_installation_ledger: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Bind the static contract to one full resolved environment instance."""

    selected_profile = _profile(profile)
    config_snapshot = snapshot_amendment6_environment_config(config)
    validate_amendment6_environment_config(
        config_snapshot,
        profile=selected_profile,
        policy_identity=policy_identity,
    )
    runtime_identity = _validated_runtime_view_identity(
        runtime_view_identity,
        profile=selected_profile,
        config_directory=config_snapshot["data_directory"],
        num_scenarios=config_snapshot["num_scenarios"],
    )
    current_installation = build_amendment6_metadrive_installation_ledger()
    installation = validate_amendment6_metadrive_installation_ledger(
        current_installation
        if metadrive_installation_ledger is None
        else metadrive_installation_ledger
    )
    if installation["logical_sha256"] != current_installation["logical_sha256"]:
        raise Amendment6EnvironmentContractError(
            "A6 supplied installation ledger does not match the current installation"
        )
    import_resolution = validate_amendment6_runtime_import_resolution_receipt(
        runtime_import_resolution,
        profile=selected_profile,
        policy_identity=(
            None
            if selected_profile == "training"
            else _symbol_identity(
                config_snapshot["agent_policy"], label="A6 agent_policy"
            )
        ),
        metadrive_installation_ledger=installation,
    )
    normalized = _normalize_resolved_config(
        _project_scene_scoped_environment_config(config_snapshot),
        path="config",
    )
    payload: dict[str, object] = {
        "schema": AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_SCHEMA,
        "static_contract_sha256": (
            AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256
        ),
        "profile": selected_profile,
        "policy_identity": _symbol_identity(
            config_snapshot["agent_policy"],
            label="A6 agent_policy",
        ),
        "horizon": config_snapshot["horizon"],
        "runtime_view_identity": runtime_identity,
        "resolved_config": normalized,
        "resolved_config_sha256": _canonical_sha256(normalized),
        "metadrive_installation_ledger_sha256": installation[
            "logical_sha256"
        ],
        "runtime_import_resolution": import_resolution,
        "runtime_import_resolution_sha256": import_resolution["logical_sha256"],
    }
    payload["instance_sha256"] = _canonical_sha256(payload)
    return validate_amendment6_environment_instance_binding(payload)


def validate_amendment6_environment_instance_binding(
    value: Mapping[str, object],
) -> dict[str, object]:
    """Validate the complete serialized A6 environment-instance identity."""

    if not isinstance(value, Mapping):
        raise TypeError("A6 environment instance binding must be a mapping")
    expected_keys = {
        "schema",
        "static_contract_sha256",
        "profile",
        "policy_identity",
        "horizon",
        "runtime_view_identity",
        "resolved_config",
        "resolved_config_sha256",
        "metadrive_installation_ledger_sha256",
        "runtime_import_resolution",
        "runtime_import_resolution_sha256",
        "instance_sha256",
    }
    if set(value) != expected_keys:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance binding keys mismatch"
        )
    if value["schema"] != AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_SCHEMA:
        raise Amendment6EnvironmentContractError(
            "unsupported A6 environment-instance schema"
        )
    if (
        value["static_contract_sha256"]
        != AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256
    ):
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance static contract mismatch"
        )
    profile = _profile(value["profile"])
    if type(value["policy_identity"]) is not str or not value["policy_identity"]:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance policy identity is invalid"
        )
    if profile == "training":
        if type(value["horizon"]) is not int or value["horizon"] < 1:
            raise Amendment6EnvironmentContractError(
                "A6 training environment-instance horizon is invalid"
            )
    elif value["horizon"] is not None:
        raise Amendment6EnvironmentContractError(
            "A6 evaluation environment-instance horizon must be None"
        )
    resolved_sha = value["resolved_config_sha256"]
    installation_sha = value["metadrive_installation_ledger_sha256"]
    import_resolution_sha = value["runtime_import_resolution_sha256"]
    instance_sha = value["instance_sha256"]
    for label, digest in (
        ("resolved_config_sha256", resolved_sha),
        ("metadrive_installation_ledger_sha256", installation_sha),
        ("runtime_import_resolution_sha256", import_resolution_sha),
        ("instance_sha256", instance_sha),
    ):
        _validate_sha256(digest, label=f"A6 environment-instance {label}")
    if _canonical_sha256(value["resolved_config"]) != resolved_sha:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance resolved config is tampered"
        )
    resolved = _normalized_mapping(
        value["resolved_config"],
        label="A6 environment-instance resolved config",
    )
    for key, expected in _COMMON_FIXED_CONFIG.items():
        _require_normalized_config_value(
            resolved,
            key,
            expected,
            path="config",
        )
    vehicle = _normalized_mapping(
        resolved.get("vehicle_config"),
        label="A6 environment-instance vehicle_config",
    )
    for key, expected in _COMMON_FIXED_VEHICLE_CONFIG.items():
        _require_normalized_config_value(
            vehicle,
            key,
            expected,
            path="config.vehicle_config",
        )
    expected_navigation = {
        "symbol": (
            "metadrive.component.navigation_module.trajectory_navigation:"
            "TrajectoryNavigation"
        )
    }
    if vehicle.get("navigation_module") != expected_navigation:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance navigation-module identity mismatch"
        )
    for key in ("data_directory", "start_scenario_index", "num_scenarios"):
        if key not in resolved:
            raise Amendment6EnvironmentContractError(
                f"A6 environment-instance resolved config lacks {key}"
            )
    if resolved["start_scenario_index"] != 0 or type(
        resolved["num_scenarios"]
    ) is not int:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance runtime scalar identity is invalid"
        )
    if resolved.get("horizon") != value["horizon"]:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance horizon disagrees with resolved config"
        )
    expected_policy = {"symbol": value["policy_identity"]}
    if resolved.get("agent_policy") != expected_policy:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance policy disagrees with resolved config"
        )
    agent_configs = _normalized_mapping(
        resolved.get("agent_configs"),
        label="A6 environment-instance agent_configs",
    )
    default_agent = _normalized_mapping(
        agent_configs.get("default_agent"),
        label="A6 environment-instance agent_configs.default_agent",
    )
    expected_scene_marker = _normalize_resolved_config(
        {
            "contract": _SCENE_SCOPED_AGENT_CONFIG_MARKER,
            "keys": list(_SCENE_SCOPED_AGENT_CONFIG_KEYS),
        },
        path="config.agent_configs.default_agent."
        "worldflowtest_scene_scoped_fields",
    )
    if (
        default_agent.get("worldflowtest_scene_scoped_fields")
        != expected_scene_marker
        or any(key in default_agent for key in _SCENE_SCOPED_AGENT_CONFIG_KEYS)
    ):
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance scene-scoped config projection mismatch"
        )
    if profile == "training" and value["policy_identity"] != (
        "metadrive.policy.env_input_policy:EnvInputPolicy"
    ):
        raise Amendment6EnvironmentContractError(
            "A6 training environment-instance policy is not EnvInputPolicy"
        )
    runtime_identity = value["runtime_view_identity"]
    if not isinstance(runtime_identity, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance runtime-view identity is invalid"
        )
    _validated_runtime_view_identity(
        runtime_identity,
        profile=profile,
        config_directory=resolved["data_directory"],
        num_scenarios=resolved["num_scenarios"],
    )
    current_installation = build_amendment6_metadrive_installation_ledger()
    if installation_sha != current_installation["logical_sha256"]:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance installation ledger is not current"
        )
    runtime_import_resolution = value["runtime_import_resolution"]
    if not isinstance(runtime_import_resolution, Mapping):
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance runtime import resolution is invalid"
        )
    validated_import_resolution = (
        validate_amendment6_runtime_import_resolution_receipt(
            runtime_import_resolution,
            profile=profile,
            policy_identity=(
                None if profile == "training" else str(value["policy_identity"])
            ),
            metadrive_installation_ledger=current_installation,
        )
    )
    if validated_import_resolution["logical_sha256"] != import_resolution_sha:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance runtime import digest mismatch"
        )
    unhashed = dict(value)
    unhashed.pop("instance_sha256")
    if _canonical_sha256(unhashed) != instance_sha:
        raise Amendment6EnvironmentContractError(
            "A6 environment-instance binding is non-canonical or tampered"
        )
    return dict(value)


def build_amendment6_reset_scoped_config_binding(
    config: object,
    *,
    environment_instance_binding: Mapping[str, object],
) -> dict[str, object]:
    """Bind MetaDrive's five legal, scenario-derived reset mutations."""

    instance = validate_amendment6_environment_instance_binding(
        environment_instance_binding
    )
    snapshot = snapshot_amendment6_environment_config(config)
    validate_amendment6_environment_config(
        snapshot,
        profile=str(instance["profile"]),
        policy_identity=(
            None
            if instance["profile"] == "training"
            else str(instance["policy_identity"])
        ),
    )
    projected = _normalize_resolved_config(
        _project_scene_scoped_environment_config(snapshot),
        path="config",
    )
    if _canonical_sha256(projected) != instance["resolved_config_sha256"]:
        raise Amendment6EnvironmentContractError(
            "A6 reset changed a construction-invariant config field"
        )
    scene_values = _normalize_resolved_config(
        _scene_scoped_agent_config(snapshot),
        path="config.agent_configs.default_agent.scene_scoped",
    )
    payload: dict[str, object] = {
        "schema": AMENDMENT6_RESET_SCOPED_CONFIG_SCHEMA,
        "environment_instance_sha256": instance["instance_sha256"],
        "scene_scoped_values": scene_values,
        "scene_scoped_values_sha256": _canonical_sha256(scene_values),
    }
    payload["reset_config_sha256"] = _canonical_sha256(payload)
    return validate_amendment6_reset_scoped_config_binding(
        payload,
        environment_instance_binding=instance,
    )


def validate_amendment6_reset_scoped_config_binding(
    value: Mapping[str, object],
    *,
    environment_instance_binding: Mapping[str, object],
) -> dict[str, object]:
    """Validate a serialized reset-scoped config binding."""

    instance = validate_amendment6_environment_instance_binding(
        environment_instance_binding
    )
    return validate_amendment6_reset_scoped_config_receipt(
        value,
        environment_instance_sha256=str(instance["instance_sha256"]),
    )


def validate_amendment6_reset_scoped_config_receipt(
    value: Mapping[str, object],
    *,
    environment_instance_sha256: str,
) -> dict[str, object]:
    """Validate reset evidence when only the pinned instance digest is present."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "environment_instance_sha256",
        "scene_scoped_values",
        "scene_scoped_values_sha256",
        "reset_config_sha256",
    }:
        raise Amendment6EnvironmentContractError(
            "A6 reset-scoped config binding keys mismatch"
        )
    if value["schema"] != AMENDMENT6_RESET_SCOPED_CONFIG_SCHEMA:
        raise Amendment6EnvironmentContractError(
            "unsupported A6 reset-scoped config schema"
        )
    _validate_sha256(
        environment_instance_sha256,
        label="A6 reset expected environment_instance_sha256",
    )
    if value["environment_instance_sha256"] != environment_instance_sha256:
        raise Amendment6EnvironmentContractError(
            "A6 reset-scoped config references the wrong environment instance"
        )
    _validate_sha256(
        value["scene_scoped_values_sha256"],
        label="A6 reset scene_scoped_values_sha256",
    )
    _validate_sha256(
        value["reset_config_sha256"],
        label="A6 reset reset_config_sha256",
    )
    if (
        _canonical_sha256(value["scene_scoped_values"])
        != value["scene_scoped_values_sha256"]
    ):
        raise Amendment6EnvironmentContractError(
            "A6 reset-scoped values are tampered"
        )
    normalized_values = _normalized_mapping(
        value["scene_scoped_values"],
        label="A6 reset-scoped values",
    )
    if set(normalized_values) != set(_SCENE_SCOPED_AGENT_CONFIG_KEYS):
        raise Amendment6EnvironmentContractError(
            "A6 reset-scoped field set mismatch"
        )
    unhashed = dict(value)
    unhashed.pop("reset_config_sha256")
    if _canonical_sha256(unhashed) != value["reset_config_sha256"]:
        raise Amendment6EnvironmentContractError(
            "A6 reset-scoped config binding is non-canonical or tampered"
        )
    return dict(value)


__all__ = [
    "AMENDMENT6_METADRIVE_DISTRIBUTION",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_ATTRIBUTE",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_ATTRIBUTE",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_INSTANCE_SCHEMA",
    "AMENDMENT6_METADRIVE_INSTALLATION_LEDGER_SCHEMA",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA",
    "AMENDMENT6_METADRIVE_ENVIRONMENT_SCHEMA_VERSION",
    "AMENDMENT6_METADRIVE_VERSION",
    "AMENDMENT6_RESET_SCOPED_CONFIG_SCHEMA",
    "AMENDMENT6_RUNTIME_IMPORT_RESOLUTION_SCHEMA",
    "Amendment6EnvironmentContractError",
    "amendment6_metadrive_environment_contract",
    "build_amendment6_ego_action_identity_binding",
    "build_amendment6_environment_instance_binding",
    "build_amendment6_metadrive_installation_ledger",
    "build_amendment6_reset_scoped_config_binding",
    "load_and_project_amendment6_runtime_view_identity",
    "project_amendment6_runtime_view_identity",
    "prepare_amendment6_environment_config",
    "snapshot_amendment6_environment_config",
    "validate_amendment6_environment_config",
    "validate_amendment6_environment_instance_binding",
    "validate_amendment6_metadrive_distribution",
    "validate_amendment6_metadrive_installation_ledger",
    "validate_amendment6_runtime_import_resolution",
    "validate_amendment6_runtime_import_resolution_receipt",
    "validate_amendment6_reset_scoped_config_binding",
    "validate_amendment6_reset_scoped_config_receipt",
]
