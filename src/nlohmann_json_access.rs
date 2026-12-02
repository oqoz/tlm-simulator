use serde_json::Value;
use std::collections::BTreeMap;

static NULL_VALUE: Value = Value::Null;

pub fn nlohmann_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn type_must_be(expected_type_name: &str, value: &Value) -> String {
    format!(
        "[json.exception.type_error.302] type must be {expected_type_name}, but is {}",
        nlohmann_type_name(value)
    )
}

pub fn at_like_nlohmann<'a>(object: &'a Value, key: &str) -> Result<&'a Value, String> {
    let Value::Object(entries) = object else {
        return Err(format!(
            "[json.exception.type_error.304] cannot use at() with {}",
            nlohmann_type_name(object)
        ));
    };
    entries
        .get(key)
        .ok_or_else(|| format!("[json.exception.out_of_range.403] key '{key}' not found"))
}

pub fn index_or_null_like_nlohmann<'a>(object: &'a Value, key: &str) -> Result<&'a Value, String> {
    match object {
        Value::Null => Ok(&NULL_VALUE),
        Value::Object(entries) => Ok(entries.get(key).unwrap_or(&NULL_VALUE)),
        other => Err(format!(
            "[json.exception.type_error.305] cannot use operator[] with a string argument with {}",
            nlohmann_type_name(other)
        )),
    }
}

pub fn get_string_like_nlohmann(value: &Value) -> Result<String, String> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| type_must_be("string", value))
}

pub fn get_integer_like_nlohmann(value: &Value) -> Result<i64, String> {
    value
        .as_i64()
        .or_else(|| value.as_u64().map(|unsigned| unsigned as i64))
        .or_else(|| value.as_f64().map(|float| float.trunc() as i64))
        .or_else(|| value.as_bool().map(i64::from))
        .ok_or_else(|| type_must_be("number", value))
}

pub fn get_integer_array_like_nlohmann(value: &Value) -> Result<Vec<i64>, String> {
    let Value::Array(elements) = value else {
        return Err(type_must_be("array", value));
    };
    elements.iter().map(get_integer_like_nlohmann).collect()
}

pub fn get_string_array_like_nlohmann(value: &Value) -> Result<Vec<String>, String> {
    let Value::Array(elements) = value else {
        return Err(type_must_be("array", value));
    };
    elements.iter().map(get_string_like_nlohmann).collect()
}

pub fn get_string_map_treating_null_as_empty(
    value: &Value,
) -> Result<BTreeMap<String, String>, String> {
    if value.is_null() {
        return Ok(BTreeMap::new());
    }
    get_string_map_like_nlohmann(value)
}

pub fn get_integer_treating_null_as_zero(value: &Value) -> Result<i64, String> {
    if value.is_null() {
        return Ok(0);
    }
    get_integer_like_nlohmann(value)
}

pub fn get_string_map_like_nlohmann(value: &Value) -> Result<BTreeMap<String, String>, String> {
    let Value::Object(entries) = value else {
        return Err(type_must_be("object", value));
    };
    entries
        .iter()
        .map(|(key, entry)| Ok((key.clone(), get_string_like_nlohmann(entry)?)))
        .collect()
}
