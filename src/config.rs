use std::fmt;

use serde::Deserialize;
use serde_json::Value;

use crate::kernel::Time;
use crate::model::MAX_ROUTERS;
use crate::model::component::Kind;

#[derive(Debug)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

fn error(message: impl Into<String>) -> ConfigError {
    ConfigError(message.into())
}

#[derive(Clone, Debug)]
pub struct Clocks {
    pub noc: Time,
    pub nop: Time,
    pub core: Time,
    pub dram: Time,
}

impl Clocks {
    pub fn from_clock_strings(clock_strings: &[String; 4]) -> Result<Self, ConfigError> {
        Ok(Self {
            noc: to_ps(parse_time_ns(&clock_strings[0])?),
            nop: to_ps(parse_time_ns(&clock_strings[1])?),
            core: to_ps(parse_time_ns(&clock_strings[2])?),
            dram: to_ps(parse_time_ns(&clock_strings[3])?),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Hardware {
    pub body_flits_per_packet: u32,
    pub router_output_depth: u32,
    pub grid_x: usize,
    pub grid_y: usize,
    pub clock_strings: [String; 4],
    pub cut_x: Vec<usize>,
    pub cut_y: Vec<usize>,
    pub kinds: Vec<Kind>,
    pub mapped_router_ids: Vec<usize>,
    pub macs_per_core: u32,
}

impl Hardware {
    pub fn routers(&self) -> usize {
        self.grid_x * self.grid_y
    }
}

pub fn parse_time_ns(text: &str) -> Result<f64, ConfigError> {
    let invalid_time = || error(format!("Invalid time format: {text}"));
    let number_end = text
        .find(|character: char| !character.is_ascii_digit() && character != '.')
        .unwrap_or(text.len());
    let (number, unit) = text.split_at(number_end);
    if number.ends_with('.') {
        return Err(invalid_time());
    }
    let value: f64 = number.parse().map_err(|_| invalid_time())?;
    let scale = match unit.trim_start() {
        "" | "ns" => 1.0,
        "ps" => 1e-3,
        "us" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        _ => return Err(invalid_time()),
    };
    Ok(value * scale)
}

fn to_ps(ns: f64) -> Time {
    (ns * 1000.0 + 0.5) as Time
}

#[derive(Deserialize)]
struct RawGrid {
    grid_x: usize,
    grid_y: usize,
}

#[derive(Deserialize)]
struct RawTiming {
    noc_clk_period: String,
    nop_clk_period: String,
    core_clk_period: String,
    dram_clk_period: String,
}

#[derive(Deserialize)]
struct RawChiplet {
    cut_x: Vec<usize>,
    cut_y: Vec<usize>,
}

#[derive(Deserialize)]
struct RawComponent {
    router_id: usize,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize, Default)]
struct RawCore {
    num_mac_units_per_core: Option<u32>,
}

#[derive(Deserialize, Default)]
struct RawNetwork {
    num_body_flit: Option<i32>,
    obuf_depth: Option<i32>,
}

#[derive(Deserialize)]
struct RawHardware {
    grid_config: RawGrid,
    #[serde(default)]
    network_config: RawNetwork,
    timing_config: RawTiming,
    chiplet_config: RawChiplet,
    component_mapping: Vec<RawComponent>,
    #[serde(default)]
    core_config: Option<RawCore>,
}

impl Hardware {
    pub fn from_value(value: Value) -> Result<Self, ConfigError> {
        let raw: RawHardware = serde_json::from_value(value)
            .map_err(|e| error(format!("invalid hardware file: {e}")))?;
        let timing = raw.timing_config;
        let clock_strings = [
            timing.noc_clk_period,
            timing.nop_clk_period,
            timing.core_clk_period,
            timing.dram_clk_period,
        ];
        let (grid_x, grid_y) = (raw.grid_config.grid_x, raw.grid_config.grid_y);
        let n = grid_x * grid_y;
        if n == 0 || n > MAX_ROUTERS {
            return Err(error(format!(
                "grid {grid_x}x{grid_y} is outside 1..={MAX_ROUTERS} routers"
            )));
        }
        let mut kinds = vec![Kind::Unmapped; n];
        let mut mapped_router_ids = Vec::new();
        for entry in raw.component_mapping {
            let kind = kinds
                .get_mut(entry.router_id)
                .ok_or_else(|| error("router outside grid"))?;
            if *kind == Kind::Unmapped {
                mapped_router_ids.push(entry.router_id);
            }
            *kind = match entry.kind.as_str() {
                "dram" => Kind::Dram,
                "core" => Kind::Core,
                other => return Err(error(format!("unknown component type: {other}"))),
            };
        }
        let cut_x = raw.chiplet_config.cut_x;
        let cut_y = raw.chiplet_config.cut_y;
        let macs_per_core = raw
            .core_config
            .unwrap_or_default()
            .num_mac_units_per_core
            .unwrap_or(1024);
        let body_flits_per_packet = raw
            .network_config
            .num_body_flit
            .filter(|&n| n > 0)
            .unwrap_or(32) as u32;
        let router_output_depth = raw
            .network_config
            .obuf_depth
            .filter(|&n| n > 0)
            .map_or(body_flits_per_packet + 1, |n| n as u32);
        if body_flits_per_packet == 0 || body_flits_per_packet > u32::from(u16::MAX) {
            return Err(error("invalid packet size"));
        }
        Ok(Self {
            body_flits_per_packet,
            router_output_depth,
            grid_x,
            grid_y,
            clock_strings,
            cut_x,
            cut_y,
            kinds,
            mapped_router_ids,
            macs_per_core,
        })
    }
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Traffic {
    #[serde(default)]
    pub flow_id: Option<i64>,
    pub src: usize,
    #[serde(default)]
    pub tensor_id: String,
    pub dst_list: Vec<usize>,
    pub bytes: u64,
    #[serde(default)]
    pub tile_ranges: Vec<(usize, u64, u64)>,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct ComputeOperation {
    pub core: usize,
    pub ops: u64,
    #[serde(default)]
    pub node: String,
    #[serde(default)]
    pub sram_read_count_from_pass_info: i64,
    #[serde(default)]
    pub sram_write_count_from_pass_info: i64,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Pass {
    #[serde(default)]
    pub pass_id: i64,
    #[serde(default)]
    pub traffic: Vec<Traffic>,
    #[serde(default)]
    pub compute_operations: Vec<ComputeOperation>,
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn type_error(expected: &str, value: &Value) -> String {
    format!(
        "[json.exception.type_error.302] type must be {expected}, but is {}",
        json_type(value)
    )
}

fn field<'a>(object: &'a Value, key: &str) -> Result<&'a Value, String> {
    if !object.is_object() {
        return Err(format!(
            "[json.exception.type_error.304] cannot use at() with {}",
            json_type(object)
        ));
    }
    object
        .get(key)
        .ok_or_else(|| format!("[json.exception.out_of_range.403] key '{key}' not found"))
}

fn integer(value: &Value) -> Result<u64, String> {
    value
        .as_u64()
        .or_else(|| value.as_i64().map(|i| i as u64))
        .or_else(|| value.as_f64().map(|f| f.trunc() as i64 as u64))
        .or_else(|| value.as_bool().map(u64::from))
        .ok_or_else(|| type_error("number", value))
}

fn array(value: &Value) -> Result<&[Value], String> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| type_error("array", value))
}

fn optional_array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], String> {
    value.get(key).map_or(Ok(&[]), array)
}

fn optional_string(value: &Value, key: &str) -> Result<String, String> {
    value.get(key).map_or(Ok(String::new()), |v| {
        v.as_str()
            .map(str::to_owned)
            .ok_or_else(|| type_error("string", v))
    })
}

impl Pass {
    pub fn from_document(value: &Value) -> Result<Self, String> {
        let mut pass = Self {
            pass_id: integer(field(value, "pass_id")?)? as i64,
            ..Self::default()
        };
        for entry in optional_array(value, "traffic")? {
            let src = integer(field(entry, "src")?)? as usize;
            let dst_list = array(field(entry, "dst_list")?)?
                .iter()
                .map(|dst| integer(dst).map(|v| v as usize))
                .collect::<Result<_, _>>()?;
            let bytes = integer(field(entry, "bytes")?)?;
            let flow_id = entry
                .get("flow_id")
                .map(integer)
                .transpose()?
                .map(|id| id as i64);
            let tensor_id = optional_string(entry, "tensor_id")?;
            let mut tile_ranges = Vec::new();
            for tile in optional_array(entry, "tile")? {
                for key in ["dim", "start", "end"] {
                    integer(field(tile, key)?)?;
                }
                tile_ranges.push((
                    integer(field(tile, "dim")?)? as usize,
                    integer(field(tile, "start")?)?,
                    integer(field(tile, "end")?)?,
                ));
            }
            pass.traffic.push(Traffic {
                flow_id,
                src,
                tensor_id,
                dst_list,
                bytes,
                tile_ranges,
            });
        }
        for entry in optional_array(value, "compute_operations")? {
            let core = integer(field(entry, "core")?)? as usize;
            let ops = integer(field(entry, "ops")?)?;
            let node = optional_string(entry, "node")?;
            let optional_count = |key: &str| -> Result<i64, String> {
                entry
                    .get(key)
                    .map(integer)
                    .transpose()
                    .map(|count| count.map_or(0, |value| value as i64))
            };
            pass.compute_operations.push(ComputeOperation {
                core,
                ops,
                node,
                sram_read_count_from_pass_info: optional_count("sram_read")?,
                sram_write_count_from_pass_info: optional_count("sram_write")?,
            });
        }
        Ok(pass)
    }
}

pub fn validate(pass: &Pass, hardware: &Hardware) -> Result<(), ConfigError> {
    let n = hardware.routers();
    for flow in &pass.traffic {
        if flow.src >= n || flow.dst_list.iter().any(|&d| d >= n) {
            return Err(error(format!(
                "flow {:?} refers to a router outside the grid",
                flow.flow_id
            )));
        }
    }
    Ok(())
}
