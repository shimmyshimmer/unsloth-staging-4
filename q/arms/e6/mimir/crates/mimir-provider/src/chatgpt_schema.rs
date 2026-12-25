// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Tool parameter schemas limited to the JSON Schema subset ChatGPT's ChatGPT models compile.

use serde_json::Value;

/// Keywords GPT-6.2 rejects with `invalid_json_schema` ("Unimplemented keys"), probed
/// against the ChatGPT endpoint in November 2026. Earlier models accept them, but
/// one such keyword in any tool fails the whole request on newer ones.
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "not",
    "if",
    "then",
    "else",
    "unevaluatedProperties",
    "unevaluatedItems",
    "$dynamicRef",
    "$dynamicAnchor",
];

/// Returns `schema` without the keywords ChatGPT rejects. They only constrain values, so
/// the model is told slightly less while tools still validate their own arguments.
/// Property names are data, not keywords, so a parameter named `not` is kept.
pub(crate) fn supported_schema(schema: &Value) -> Value {
    let mut schema = schema.clone();
    strip(&mut schema);
    schema
}

fn strip(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    for keyword in UNSUPPORTED_KEYWORDS {
        object.remove(*keyword);
    }
    for (keyword, value) in object.iter_mut() {
        match (keyword.as_str(), value) {
            ("items" | "additionalProperties" | "additionalItems", value @ Value::Object(_)) => {
                strip(value);
            }
            ("items" | "prefixItems" | "anyOf" | "oneOf" | "allOf", Value::Array(schemas)) => {
                schemas.iter_mut().for_each(strip);
            }
            (
                "properties" | "patternProperties" | "$defs" | "definitions",
                Value::Object(schemas),
            ) => schemas.values_mut().for_each(strip),
            _ => {}
        }
    }
}
