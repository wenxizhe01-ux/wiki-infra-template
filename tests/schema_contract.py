"""Small schema validator used by contract tests.

The CI environment intentionally avoids extra Python dependencies. These tests
only need the Draft 7 subset used by the roadmap schemas, so this helper keeps
the checks local and explicit instead of requiring the external jsonschema
package.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContractError:
    json_path: str
    message: str


def validate_contract(schema: dict[str, Any], data: Any) -> list[ContractError]:
    errors: list[ContractError] = []
    _validate(schema, data, "$", errors)
    return sorted(errors, key=lambda error: error.json_path)


def _validate(schema: dict[str, Any], data: Any, path: str, errors: list[ContractError]) -> None:
    for subschema in schema.get("allOf", []):
        if isinstance(subschema, dict):
            _validate(subschema, data, path, errors)

    if "const" in schema and data != schema["const"]:
        errors.append(ContractError(path, f"{schema['const']!r} was expected"))
        return

    if "enum" in schema and data not in schema["enum"]:
        errors.append(ContractError(path, f"{data!r} is not one of {schema['enum']!r}"))
        return

    schema_type = schema.get("type")
    if schema_type is not None and not _type_matches(schema_type, data):
        errors.append(ContractError(path, f"{data!r} is not of type {schema_type!r}"))
        return

    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(ContractError(path, f"{data!r} is too short"))
        if "pattern" in schema and re.match(schema["pattern"], data) is None:
            errors.append(ContractError(path, f"{data!r} does not match {schema['pattern']!r}"))

    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(ContractError(path, f"{data!r} should be non-empty"))
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(ContractError(path, f"{data!r} has too many items"))
        contains_schema = schema.get("contains")
        if isinstance(contains_schema, dict):
            if not any(not validate_contract(contains_schema, item) for item in data):
                errors.append(ContractError(path, "does not contain a required matching item"))
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(data):
                _validate(item_schema, item, f"{path}[{index}]", errors)

    if isinstance(data, dict):
        required = schema.get("required", [])
        if isinstance(required, list):
            for key in required:
                if key not in data:
                    errors.append(ContractError(path, f"{key!r} is a required property"))

        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            for key, value in data.items():
                prop_schema = properties.get(key)
                if isinstance(prop_schema, dict):
                    _validate(prop_schema, value, f"{path}.{key}", errors)
                elif schema.get("additionalProperties") is False:
                    errors.append(ContractError(f"{path}.{key}", "additional properties are not allowed"))


def _type_matches(schema_type: str, data: Any) -> bool:
    if schema_type == "object":
        return isinstance(data, dict)
    if schema_type == "array":
        return isinstance(data, list)
    if schema_type == "string":
        return isinstance(data, str)
    if schema_type == "integer":
        return isinstance(data, int) and not isinstance(data, bool)
    if schema_type == "boolean":
        return isinstance(data, bool)
    return True
