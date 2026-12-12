use std::collections::VecDeque;
use std::fmt::Write;

use serde_json::Value;

#[derive(Debug)]
pub struct Arguments {
    pub layer_group: String,
    pub placement: String,
    pub hardware: String,
    pub group: String,
    pub pass_info: String,
    pub pass_mode: String,
    pub mode: String,
    pub log_directory: Option<String>,
}

impl Arguments {
    pub fn parse(program: &str, arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut input = Self {
            layer_group: String::new(),
            placement: String::new(),
            hardware: String::new(),
            group: String::new(),
            pass_info: String::new(),
            pass_mode: "external".into(),
            mode: "tlm".into(),
            log_directory: None,
        };
        let mut arguments: VecDeque<_> = arguments.collect();
        while let Some(argument) = arguments.pop_front() {
            if let Some((name, value)) = argument.split_once('=') {
                let field = match name {
                    "--hardware" => &mut input.hardware,
                    "--group" => {
                        input.group = format!("layer_group_{value}");
                        continue;
                    }
                    "--layer_group" | "--layer-group" => &mut input.layer_group,
                    "--lp-sm" | "--lp_sm" => &mut input.placement,
                    "--mode" => &mut input.mode,
                    "--pass-mode" | "--pass_mode" => &mut input.pass_mode,
                    "--pass_info" | "--pass-info" => &mut input.pass_info,
                    "--log-dir" | "--log_dir" => {
                        let mut log_directory = value.to_owned();
                        if !log_directory.is_empty() && !log_directory.ends_with('/') {
                            log_directory.push('/');
                        }
                        input.log_directory = Some(log_directory);
                        continue;
                    }
                    "--stats-window" => {
                        let value = value.trim_start();
                        if !value
                            .char_indices()
                            .map(|(offset, _)| offset)
                            .chain(std::iter::once(value.len()))
                            .any(|end| value[..end].parse::<f64>().is_ok())
                        {
                            return Err("stod".into());
                        }
                        continue;
                    }
                    _ => return Err(format!("Error: Invalid argument '{argument}'")),
                };
                *field = value.into();
            } else if argument.starts_with('-') {
                return Err(format!("Error: Invalid argument '{argument}'"));
            } else if input.hardware.is_empty() && arguments.len() >= 3 {
                input.layer_group = argument;
                input.placement = arguments.pop_front().unwrap();
                input.hardware = arguments.pop_front().unwrap();
                input.group = arguments.pop_front().unwrap();
            } else if input.hardware.is_empty() {
                input.hardware = argument;
            } else if input.group.is_empty() {
                input.group = argument;
            } else {
                return Err(format!(
                    "Error: Unrecognized positional argument '{argument}'"
                ));
            }
        }
        if input.hardware.is_empty() {
            return Err(format!(
                "Usage: {program}--hardware=<hardware.json> --group=<group_id> [--layer_group=<layer_group_X.json>] [--lp-sm=<LP-SM.json>] [--pass_info=<pass_info.json>] [--pass-mode=<internal|external|compare>] [--mode=<tlm|analytical>] [--log-dir=<path>]\nLegacy form also supported: {program} <layer_group_X.json> <LP-SM.json> <hardware.json> <group_id>\n\n  --group:    Group identifier (e.g., 'layer_group_0', 'layer_group_1')\n  --log-dir:  Write TLM CSV logs to this directory"
            ));
        }
        if input.group.is_empty() {
            return Err("Error: group_id not provided. Use --group=<group_id>".into());
        }
        input.pass_mode = match input.pass_mode.as_str() {
            "i" => "internal",
            "e" => "external",
            "c" => "compare",
            name => name,
        }
        .to_owned();
        if matches!(input.pass_mode.as_str(), "external" | "compare") && input.pass_info.is_empty()
        {
            return Err(format!(
                "Error: pass_mode '{}' requires --pass_info=<path> argument",
                input.pass_mode
            ));
        }
        if matches!(input.pass_mode.as_str(), "internal" | "compare")
            && (input.layer_group.is_empty() || input.placement.is_empty())
        {
            return Err(format!(
                "Error: pass_mode '{}' requires layer_group and LP-SM files (use --layer_group= and --lp-sm= or legacy positional form)",
                input.pass_mode
            ));
        }
        if !matches!(input.mode.as_str(), "tlm" | "analytical") {
            return Err(format!(
                "Error: Invalid mode '{}'. Use 'tlm' or 'analytical'",
                input.mode
            ));
        }
        if !matches!(
            input.pass_mode.as_str(),
            "internal" | "external" | "compare"
        ) {
            return Err(format!(
                "Error: Invalid pass_mode '{}'. Use 'internal', 'external', or 'compare'",
                input.pass_mode
            ));
        }
        Ok(input)
    }

    pub fn print_inputs(&self) {
        let file_or_none = |file: &String| {
            if file.is_empty() {
                "(none)".to_owned()
            } else {
                file.clone()
            }
        };
        println!(
            "Mode: {} | pass_mode: {} | log_dir: {}\n  Layer group: {}\n  LP-SM:       {}\n  Hardware:    {}\n  Group ID:    {}\n",
            self.mode.to_uppercase(),
            self.pass_mode,
            self.log_directory.as_deref().unwrap_or("(none)"),
            file_or_none(&self.layer_group),
            file_or_none(&self.placement),
            self.hardware,
            self.group
        );
    }
}

pub fn configuration_debug(hardware: &Value, partitions: &Value) -> String {
    let mut text = String::from("\n\n=== CONFIG DEBUG INFO ===\n\n");
    let partitions = partitions.as_object().into_iter().flatten();
    writeln!(text, "Partitions ({} groups):", partitions.clone().count()).unwrap();
    for (group, nodes) in partitions {
        writeln!(text, "  {group}:").unwrap();
        for (field, title) in [("compute_nodes", "Compute"), ("tensor_nodes", "Tensor")] {
            let entries = nodes[field].as_object().into_iter().flatten();
            writeln!(text, "    {title} nodes ({}):", entries.clone().count()).unwrap();
            for (name, entry) in entries {
                if entry["is_reference"] == true {
                    writeln!(
                        text,
                        "      {name}: reference to group_{}",
                        entry["source_group"].as_str().unwrap_or_default()
                    )
                    .unwrap();
                } else {
                    writeln!(
                        text,
                        "      {name}: router_ids={}, partition_dims={}",
                        entry["router_ids"], entry["partition_dims"]
                    )
                    .unwrap();
                }
            }
        }
    }
    let grid = &hardware["grid_config"];
    let counts = &hardware["components"];
    writeln!(
        text,
        "\nHardware Configuration:\n  Grid: {}x{}\n  Cores: {}, DRAM: {}",
        grid["grid_x"], grid["grid_y"], counts["num_cores"], counts["num_drams"]
    )
    .unwrap();
    let clocks = ["noc", "nop", "core", "dram"].map(|clock| {
        hardware["timing_config"][format!("{clock}_clk_period")]
            .as_str()
            .unwrap_or_default()
    });
    writeln!(
        text,
        "  Clock periods: NoC={}, NoP={}, Core={}, DRAM={}",
        clocks[0], clocks[1], clocks[2], clocks[3]
    )
    .unwrap();
    let network = &hardware["network_config"];
    let body_flits = network["num_body_flit"].as_i64().unwrap_or(0);
    let output_depth = network["obuf_depth"].as_i64().unwrap_or(0);
    if body_flits != 0 || output_depth != 0 {
        writeln!(text, "  Network sizing: num_body_flit={body_flits}, obuf_depth={output_depth}  (0 = default MAX_NUM_BODY_FLIT compile-time)").unwrap();
    }
    writeln!(text, "  Chiplet partitioning:").unwrap();
    for axis in ["cut_x", "cut_y"] {
        writeln!(
            text,
            "    {axis}: {}",
            hardware["chiplet_config"][axis]
                .to_string()
                .replace(",", ", ")
        )
        .unwrap();
    }
    let components = hardware["component_mapping"]
        .as_array()
        .into_iter()
        .flatten();
    let count = components.clone().count();
    writeln!(text, "\nComponent Mapping ({count}):").unwrap();
    for entry in components.take(10) {
        writeln!(
            text,
            "  router_id={} ({})",
            entry["router_id"],
            entry["type"].as_str().unwrap_or_default()
        )
        .unwrap();
    }
    if count > 10 {
        writeln!(text, "  ... and {} more", count - 10).unwrap();
    }
    text.push_str("\n=== END CONFIG DEBUG ===\n");
    text
}

#[cfg(test)]
mod tests {
    use super::Arguments;

    #[test]
    fn log_directory_is_set_only_when_the_option_is_present() {
        let required_arguments = ["--hardware=h", "--group=A", "--pass_info=p", "--mode=tlm"];
        for (log_option, expected_directory) in [
            (None, None),
            (Some("--log-dir=./logs"), Some("./logs/")),
            (Some("--log_dir=./logs/"), Some("./logs/")),
        ] {
            let arguments = required_arguments
                .into_iter()
                .chain(log_option)
                .map(str::to_owned);
            let parsed = Arguments::parse("tlm_sim", arguments).unwrap();
            assert_eq!(parsed.log_directory.as_deref(), expected_directory);
        }
    }
}
