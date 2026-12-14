use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::Deserialize;

use super::{
    Edge, Graph, GroupPlan, Node, Partition, Tensor, Transform, TransformChain,
    assign_compute_tiles, generate_traffic,
};
use crate::config::{ClockPeriodsNs, Hardware, SRAM_BYTES_PER_CORE};
use crate::model::MAX_ROUTERS;
use crate::model::component::Kind;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Case {
    hardware: CaseHardware,
    layer_groups: Vec<LayerGroup>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerGroup {
    id: String,
    nodes: BTreeMap<String, CaseNode>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseHardware {
    mapping: RouterMapping,
    clock_period_ns: ClockPeriodsNs,
    cut: ChipletCut,
    mac_units_per_core: Option<u32>,
    body_flit: Option<u16>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RouterMapping {
    dram: Vec<usize>,
    core: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChipletCut {
    x: Vec<usize>,
    y: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum CaseNode {
    Input {
        axes: String,
        shape: Vec<usize>,
        placement: CasePlacement,
    },
    Weight {
        axes: String,
        shape: Vec<usize>,
        placement: CasePlacement,
    },
    Compute {
        einsum: String,
        inputs: Vec<CaseInput>,
        placement: CasePlacement,
    },
    Output {
        from: String,
        placement: CasePlacement,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CasePlacement {
    routers: Vec<usize>,
    #[serde(default)]
    split: BTreeMap<String, usize>,
    #[serde(default)]
    alignment: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CaseInput {
    Direct(String),
    Transformed(TransformedInput),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransformedInput {
    from: String,
    transforms: Vec<Transform>,
}

#[derive(Clone)]
struct NodeTensor {
    id: String,
    axes: String,
    shape: Vec<usize>,
}

struct ResolvedInput {
    from: String,
    transform_chain: Option<TransformChain>,
}

struct ResolvedNode {
    placement: CasePlacement,
    tensor: NodeTensor,
    inputs: Vec<ResolvedInput>,
    einsum: String,
    resource: Kind,
    macs: u64,
    is_weight: bool,
    is_output: bool,
}

impl CaseHardware {
    fn into_hardware(self) -> Result<Hardware, String> {
        let periods = self.clock_period_ns;
        for (name, period) in [
            ("noc", periods.noc),
            ("nop", periods.nop),
            ("core", periods.core),
            ("dram", periods.dram),
        ] {
            if !period.is_finite() || period < 0.001 || period >= u64::MAX as f64 / 1000.0 {
                return Err(format!(
                    "clock_period_ns.{name} is outside the 1 ps clock range"
                ));
            }
        }
        let macs_per_core = self.mac_units_per_core.unwrap_or(1024);
        if macs_per_core == 0 {
            return Err("mac_units_per_core must be positive".into());
        }
        let body_flits_per_packet = u32::from(self.body_flit.unwrap_or(16));
        if body_flits_per_packet == 0 {
            return Err("body_flit must be positive".into());
        }
        let grid_extent = |axis: &str, cuts: &[usize]| {
            cuts.iter()
                .try_fold(0usize, |extent, &size| {
                    if size == 0 {
                        return None;
                    }
                    extent.checked_add(size)
                })
                .filter(|&extent| extent > 0)
                .ok_or_else(|| format!("cut.{axis} must contain positive chiplet sizes"))
        };
        let grid_x = grid_extent("x", &self.cut.x)?;
        let grid_y = grid_extent("y", &self.cut.y)?;
        let router_count = grid_x.saturating_mul(grid_y);
        if router_count > MAX_ROUTERS {
            return Err(format!(
                "grid {grid_x}x{grid_y} is outside 1..={MAX_ROUTERS} routers"
            ));
        }

        let mut kinds = vec![Kind::Unmapped; router_count];
        for (name, kind, routers) in [
            ("dram", Kind::Dram, self.mapping.dram),
            ("core", Kind::Core, self.mapping.core),
        ] {
            for router in routers {
                let slot = kinds
                    .get_mut(router)
                    .ok_or_else(|| format!("mapping.{name} router {router} is outside the grid"))?;
                if *slot != Kind::Unmapped {
                    return Err(format!(
                        "router {router} is listed more than once in mapping"
                    ));
                }
                *slot = kind;
            }
        }
        let mapped_router_ids = kinds
            .iter()
            .enumerate()
            .filter_map(|(router, &kind)| (kind != Kind::Unmapped).then_some(router))
            .collect();
        reject_chiplets_mixing_dram_and_cores(&self.cut.x, &self.cut.y, &kinds)?;
        Ok(Hardware {
            body_flits_per_packet,
            router_output_depth: body_flits_per_packet + 1,
            grid_x,
            grid_y,
            clock_periods_ns: periods,
            cut_x: self.cut.x,
            cut_y: self.cut.y,
            kinds,
            mapped_router_ids,
            macs_per_core,
        })
    }
}

fn chiplet_ranges(cuts: &[usize]) -> Vec<Range<usize>> {
    let mut start = 0;
    cuts.iter()
        .map(|&size| {
            start += size;
            start - size..start
        })
        .collect()
}

fn reject_chiplets_mixing_dram_and_cores(
    cut_x: &[usize],
    cut_y: &[usize],
    kinds: &[Kind],
) -> Result<(), String> {
    let grid_x = cut_x.iter().sum::<usize>();
    for rows in chiplet_ranges(cut_y) {
        for columns in chiplet_ranges(cut_x) {
            let holds = |wanted| {
                rows.clone()
                    .any(|y| columns.clone().any(|x| kinds[y * grid_x + x] == wanted))
            };
            if holds(Kind::Dram) && holds(Kind::Core) {
                return Err(format!(
                    "chiplet starting at column {}, row {} has both DRAM and cores",
                    columns.start, rows.start
                ));
            }
        }
    }
    Ok(())
}

impl Case {
    pub(crate) fn prepare(
        mut self,
        selected: Option<&str>,
    ) -> Result<(Hardware, Vec<GroupPlan>), String> {
        self.select_groups(selected)?;
        let hardware = self.hardware.into_hardware()?;
        let groups = self
            .layer_groups
            .into_iter()
            .map(|group| {
                let id = group.id.clone();
                group
                    .generate(&hardware)
                    .map_err(|error| format!("layer group {id:?}: {error}"))
            })
            .collect::<Result<_, _>>()?;
        Ok((hardware, groups))
    }

    fn select_groups(&mut self, selected: Option<&str>) -> Result<(), String> {
        let groups = &mut self.layer_groups;
        if groups.is_empty() {
            return Err("case must contain at least one layer group".into());
        }
        let mut ids = BTreeSet::new();
        for group in groups.iter() {
            let id = &group.id;
            if id.is_empty()
                || !id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
            {
                return Err(format!(
                    "invalid layer group id {id:?}; use letters, digits, '-' or '_'"
                ));
            }
            if !ids.insert(id) {
                return Err(format!("duplicate layer group id {id:?}"));
            }
        }
        if let Some(selected) = selected {
            groups.retain(|group| group.id == selected);
            if groups.is_empty() {
                return Err(format!("case has no layer group {selected:?}"));
            }
        }
        Ok(())
    }
}

impl LayerGroup {
    fn generate(self, hardware: &Hardware) -> Result<GroupPlan, String> {
        let mut pending = self.nodes;
        for (name, node) in &pending {
            for source in node.sources() {
                match pending.get(source) {
                    None => return Err(format!("node {name:?} reads unknown node {source:?}")),
                    Some(CaseNode::Output { .. }) => {
                        return Err(format!("node {name:?} reads output node {source:?}"));
                    }
                    Some(_) => {}
                }
            }
        }
        let mut graph = Graph {
            nodes: BTreeMap::new(),
            edges: BTreeMap::new(),
            tensors: BTreeMap::new(),
        };
        let mut tensors = BTreeMap::new();
        let mut partitions = BTreeMap::new();
        let mut occupied_cores = BTreeSet::new();
        let mut result = GroupPlan {
            id: self.id,
            ..GroupPlan::default()
        };
        while !pending.is_empty() {
            let name = pending
                .iter()
                .find(|(_, node)| node.sources().all(|source| tensors.contains_key(source)))
                .map(|(name, _)| name.clone())
                .ok_or("cyclic node dependencies")?;
            let spec = pending.remove(&name).unwrap();
            let resolved = spec
                .resolve(&name, &tensors)
                .map_err(|error| format!("node {name:?}: {error}"))?;
            let (partition, alignment) = resolved
                .placement
                .build_partition(&resolved.tensor, resolved.resource, hardware)
                .map_err(|error| format!("node {name:?}: {error}"))?;
            if resolved.resource == Kind::Core {
                for &router in &partition.router_ids {
                    if !occupied_cores.insert(router) {
                        return Err(format!("node {name:?} shares core router {router}"));
                    }
                }
            }

            let mut input_edges = Vec::with_capacity(resolved.inputs.len());
            for (position, input) in resolved.inputs.into_iter().enumerate() {
                let edge_id = format!("{name}:{position}");
                graph
                    .nodes
                    .get_mut(&input.from)
                    .unwrap()
                    .output_edges
                    .push(edge_id.clone());
                graph.edges.insert(
                    edge_id.clone(),
                    Edge {
                        tensor_ref: tensors[&input.from].id.clone(),
                        source_node: input.from,
                        target_node: name.clone(),
                        transform_chain: input.transform_chain,
                    },
                );
                input_edges.push(edge_id);
            }
            if !resolved.is_output {
                let previous = graph.tensors.insert(
                    resolved.tensor.id.clone(),
                    Tensor {
                        shape: resolved.tensor.shape.clone(),
                        is_weight: resolved.is_weight,
                    },
                );
                if previous.is_some() {
                    return Err(format!("duplicate tensor name {:?}", resolved.tensor.id));
                }
                tensors.insert(name.clone(), resolved.tensor);
            }
            graph.nodes.insert(
                name.clone(),
                Node {
                    einsum_equation: resolved.einsum,
                    kind: resolved.resource,
                    input_edges,
                    output_edges: Vec::new(),
                    alignment,
                },
            );
            partitions.insert(name, partition);
            result.operations = resolved
                .macs
                .checked_mul(2)
                .and_then(|operations| result.operations.checked_add(operations))
                .ok_or("operation count overflow")?;
        }
        result.pass.traffic = generate_traffic(&graph, &partitions)?;
        assign_compute_tiles(&graph, &partitions, &mut result)?;
        if result
            .pass
            .compute_operations
            .iter()
            .any(|operation| operation.ops > u64::from(u32::MAX))
        {
            return Err("a compute tile exceeds the simulator's operation limit".into());
        }
        if result.sram_capacity > SRAM_BYTES_PER_CORE {
            return Err(format!(
                "a core needs {} bytes of SRAM, above the {SRAM_BYTES_PER_CORE} bytes per core",
                result.sram_capacity
            ));
        }
        Ok(result)
    }
}

impl CaseNode {
    fn sources(&self) -> impl Iterator<Item = &str> {
        let (inputs, output_source): (&[CaseInput], Option<&str>) = match self {
            Self::Compute { inputs, .. } => (inputs, None),
            Self::Output { from, .. } => (&[], Some(from)),
            _ => (&[], None),
        };
        inputs.iter().map(CaseInput::source).chain(output_source)
    }

    fn resolve(
        self,
        name: &str,
        tensors: &BTreeMap<String, NodeTensor>,
    ) -> Result<ResolvedNode, String> {
        let is_weight = matches!(&self, Self::Weight { .. });
        match self {
            Self::Input {
                axes,
                shape,
                placement,
            }
            | Self::Weight {
                axes,
                shape,
                placement,
            } => {
                validate_axes(&axes, shape.len())?;
                element_count(shape.iter().copied())?;
                let id = if is_weight {
                    name.to_owned()
                } else {
                    format!("{name}_output")
                };
                Ok(ResolvedNode {
                    tensor: NodeTensor {
                        id,
                        axes: axes.clone(),
                        shape,
                    },
                    einsum: format!("{axes}->{axes}"),
                    resource: Kind::Dram,
                    placement,
                    inputs: Vec::new(),
                    macs: 0,
                    is_weight,
                    is_output: false,
                })
            }
            Self::Output { from, placement } => {
                let tensor = tensors[&from].clone();
                Ok(ResolvedNode {
                    einsum: format!("{0}->{0}", tensor.axes),
                    tensor,
                    placement,
                    resource: Kind::Dram,
                    inputs: vec![ResolvedInput {
                        from,
                        transform_chain: None,
                    }],
                    macs: 0,
                    is_weight: false,
                    is_output: true,
                })
            }
            Self::Compute {
                einsum,
                inputs,
                placement,
            } => {
                let (operands, output_axes) = einsum
                    .split_once("->")
                    .ok_or("expected an explicit einsum output")?;
                let operands: Vec<_> = operands.split(',').collect();
                if inputs.is_empty() || inputs.len() != operands.len() {
                    return Err("expected one input for each einsum operand".into());
                }
                let mut resolved_inputs = Vec::with_capacity(inputs.len());
                let mut axis_lengths = BTreeMap::new();
                for (input, axes) in inputs.into_iter().zip(operands) {
                    let input = input.resolve(tensors)?;
                    let shape = input
                        .transform_chain
                        .as_ref()
                        .and_then(|chain| chain.shapes.last())
                        .unwrap_or(&tensors[&input.from].shape);
                    if axes.is_empty()
                        || axes.len() != shape.len()
                        || !axes.bytes().all(|axis| axis.is_ascii_alphabetic())
                    {
                        return Err(format!(
                            "operand {axes:?} does not describe shape {shape:?}"
                        ));
                    }
                    for (axis, &length) in axes.bytes().zip(shape) {
                        if axis_lengths
                            .insert(axis, length)
                            .is_some_and(|previous| previous != length)
                        {
                            return Err(format!(
                                "inconsistent length of einsum axis {}",
                                char::from(axis)
                            ));
                        }
                    }
                    resolved_inputs.push(input);
                }
                validate_axes(output_axes, output_axes.len())?;
                let shape = output_axes
                    .bytes()
                    .map(|axis| {
                        axis_lengths.get(&axis).copied().ok_or_else(|| {
                            format!("unknown einsum output axis {}", char::from(axis))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let macs = element_count(axis_lengths.into_values())?;
                Ok(ResolvedNode {
                    tensor: NodeTensor {
                        id: format!("{name}_output"),
                        axes: output_axes.to_owned(),
                        shape,
                    },
                    inputs: resolved_inputs,
                    einsum,
                    placement,
                    resource: Kind::Core,
                    macs,
                    is_weight: false,
                    is_output: false,
                })
            }
        }
    }
}

impl CaseInput {
    fn source(&self) -> &str {
        match self {
            Self::Direct(from) => from,
            Self::Transformed(input) => &input.from,
        }
    }

    fn resolve(self, tensors: &BTreeMap<String, NodeTensor>) -> Result<ResolvedInput, String> {
        let Self::Transformed(input) = self else {
            return Ok(ResolvedInput {
                from: self.source().to_owned(),
                transform_chain: None,
            });
        };
        let mut shapes = vec![tensors[&input.from].shape.clone()];
        for transform in &input.transforms {
            let previous = shapes.last().unwrap();
            let shape = match transform {
                Transform::Reshape { target_shape } => {
                    let target = target_shape
                        .iter()
                        .map(|&size| {
                            usize::try_from(size)
                                .map_err(|_| "reshape dimensions must be positive".to_owned())
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if element_count(target.iter().copied())?
                        != element_count(previous.iter().copied())?
                    {
                        return Err("reshape must preserve the number of tensor elements".into());
                    }
                    target
                }
                Transform::Transpose { permutation } => {
                    if permutation.len() != previous.len()
                        || !permutation
                            .iter()
                            .copied()
                            .collect::<BTreeSet<_>>()
                            .into_iter()
                            .eq(0..previous.len())
                    {
                        return Err(format!(
                            "invalid permutation {permutation:?} for shape {previous:?}"
                        ));
                    }
                    permutation.iter().map(|&axis| previous[axis]).collect()
                }
            };
            shapes.push(shape);
        }
        Ok(ResolvedInput {
            from: input.from,
            transform_chain: Some(TransformChain {
                ops: input.transforms,
                shapes,
            }),
        })
    }
}

impl CasePlacement {
    fn build_partition(
        self,
        tensor: &NodeTensor,
        resource: Kind,
        hardware: &Hardware,
    ) -> Result<(Partition, BTreeMap<u8, usize>), String> {
        for axis in self.split.keys().chain(self.alignment.keys()) {
            if axis.len() != 1 || !tensor.axes.contains(axis) {
                return Err(format!("unknown placement axis {axis:?}"));
            }
        }
        if resource != Kind::Core && !self.alignment.is_empty() {
            return Err("placement alignment applies to compute nodes".into());
        }
        let mut partition_dims = Vec::with_capacity(tensor.axes.len());
        let mut alignment = BTreeMap::new();
        for (axis, &length) in tensor.axes.chars().zip(&tensor.shape) {
            let axis = axis.to_string();
            let parts = self.split.get(&axis).copied().unwrap_or(1);
            let align = self.alignment.get(&axis).copied().unwrap_or(1);
            if align == 0 || !length.is_multiple_of(align) || parts == 0 || parts > length / align {
                return Err(format!(
                    "cannot split axis {axis:?} of length {length} into {parts} parts with alignment {align}"
                ));
            }
            partition_dims.push(parts);
            if align > 1 {
                alignment.insert(axis.as_bytes()[0], align);
            }
        }
        let count = element_count(partition_dims.iter().copied())?;
        if count != self.routers.len() as u64 {
            return Err(format!(
                "expected {count} routers for {partition_dims:?}, got {}",
                self.routers.len()
            ));
        }
        for &router in &self.routers {
            if hardware.kinds.get(router) != Some(&resource) {
                return Err(format!(
                    "router {router} must have a {resource:?} component"
                ));
            }
        }
        Ok((
            Partition {
                router_ids: self.routers,
                partition_dims,
            },
            alignment,
        ))
    }
}

fn validate_axes(axes: &str, rank: usize) -> Result<(), String> {
    if axes.is_empty()
        || axes.len() != rank
        || !axes.bytes().all(|axis| axis.is_ascii_alphabetic())
        || axes.bytes().collect::<BTreeSet<_>>().len() != rank
    {
        return Err(format!(
            "expected {rank} distinct tensor axes, got {axes:?}"
        ));
    }
    Ok(())
}

fn element_count(dimensions: impl IntoIterator<Item = usize>) -> Result<u64, String> {
    dimensions.into_iter().try_fold(1u64, |count, dimension| {
        if dimension == 0 {
            return Err("tensor dimensions must be positive".into());
        }
        count
            .checked_mul(dimension as u64)
            .ok_or_else(|| "tensor size overflow".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn case_uses_explicit_weight_kind_and_output_axis_router_order() {
        let case: Case = serde_json::from_value(json!({
            "hardware": {
                "mapping": {"dram": [5, 0], "core": [4, 1, 3, 2]},
                "clock_period_ns": {"noc": 1, "nop": 1, "core": 0.25, "dram": 1},
                "cut": {"x": [1, 4, 1], "y": [1]}
            },
            "layer_groups": [{
                "id": "projection",
                "nodes": {
                    "input_with_weight_in_name": {
                        "kind": "input", "axes": "ab", "shape": [5, 3],
                        "placement": {"routers": [0]}
                    },
                    "coefficients": {
                        "kind": "weight", "axes": "j", "shape": [5],
                        "placement": {"routers": [0]}
                    },
                    "project": {
                        "kind": "compute", "einsum": "ji,j->ij",
                        "inputs": ["input_with_weight_in_name", "coefficients"],
                        "placement": {"split": {"i": 2, "j": 2}, "routers": [1, 2, 3, 4]}
                    },
                    "sink": {"kind": "output", "from": "project", "placement": {"routers": [5]}}
                }
            }]
        }))
        .unwrap();
        let (hardware, groups) = case.prepare(Some("projection")).unwrap();
        assert_eq!(hardware.macs_per_core, 1024);
        assert_eq!(hardware.body_flits_per_packet, 16);
        assert_eq!(hardware.router_output_depth, 17);
        let [generated] = groups.as_slice() else {
            panic!("expected one group");
        };
        assert_eq!(generated.operations, 30);
        assert_eq!(
            generated
                .pass
                .compute_operations
                .iter()
                .map(|op| (op.core, op.ops))
                .collect::<Vec<_>>(),
            [(1, 6), (2, 4), (3, 3), (4, 2)]
        );
        let transferred_tensors: BTreeSet<_> = generated
            .pass
            .traffic
            .iter()
            .map(|flow| flow.tensor_id.as_str())
            .collect();
        assert_eq!(
            transferred_tensors,
            BTreeSet::from(["input_with_weight_in_name_output", "project_output"])
        );
    }

    #[test]
    fn groups_keep_input_order_and_require_unique_ids() {
        let document = |ids: &[&str]| -> Case {
            serde_json::from_value(json!({
                "hardware": {
                    "mapping": {"dram": [0], "core": [1]},
                    "clock_period_ns": {"noc": 1, "nop": 1, "core": 0.25, "dram": 1},
                    "cut": {"x": [1, 1], "y": [1]}
                },
                "layer_groups": ids.iter().map(|id| json!({"id": id, "nodes": {}})).collect::<Vec<_>>()
            }))
            .unwrap()
        };
        let selected_ids = |selected| {
            document(&["B", "A"])
                .prepare(selected)
                .unwrap()
                .1
                .into_iter()
                .map(|group| group.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(selected_ids(None), ["B", "A"]);
        assert_eq!(selected_ids(Some("A")), ["A"]);
        assert!(document(&["A"]).prepare(Some("B")).is_err());
        assert!(document(&["A", "A"]).prepare(None).is_err());
        assert!(document(&[]).prepare(None).is_err());
    }

    #[test]
    fn grouped_mapping_preserves_unmapped_routers_and_rejects_invalid_ids() {
        let hardware_document = |core: &[usize]| -> CaseHardware {
            serde_json::from_value(json!({
                "mapping": {"dram": [3, 0], "core": core},
                "clock_period_ns": {"noc": 1, "nop": 1, "core": 0.25, "dram": 1},
                "cut": {"x": [1, 2, 1], "y": [1]}
            }))
            .unwrap()
        };
        let hardware = hardware_document(&[2]).into_hardware().unwrap();
        assert_eq!((hardware.grid_x, hardware.grid_y), (4, 1));
        assert_eq!(hardware.mapped_router_ids, [0, 2, 3]);
        assert_eq!(
            hardware.kinds,
            [Kind::Dram, Kind::Unmapped, Kind::Core, Kind::Dram]
        );

        assert!(
            hardware_document(&[2, 0])
                .into_hardware()
                .unwrap_err()
                .contains("more than once")
        );
        assert!(
            hardware_document(&[2, 4])
                .into_hardware()
                .unwrap_err()
                .contains("outside the grid")
        );
    }

    fn hardware_with(
        mapping: serde_json::Value,
        cut: serde_json::Value,
    ) -> Result<Hardware, String> {
        serde_json::from_value::<CaseHardware>(json!({
            "mapping": mapping,
            "clock_period_ns": {"noc": 1, "nop": 1, "core": 0.25, "dram": 1},
            "cut": cut
        }))
        .unwrap()
        .into_hardware()
    }

    #[test]
    fn body_flit_sets_the_packet_size() {
        let hardware = |body_flit: serde_json::Value| {
            serde_json::from_value::<CaseHardware>(json!({
                "mapping": {"dram": [0], "core": [1]},
                "clock_period_ns": {"noc": 1, "nop": 1, "core": 1, "dram": 1},
                "cut": {"x": [1, 1], "y": [1]},
                "body_flit": body_flit
            }))
            .map_err(|error| error.to_string())
            .and_then(CaseHardware::into_hardware)
        };
        let explicit = hardware(json!(32)).unwrap();
        assert_eq!(
            (explicit.body_flits_per_packet, explicit.router_output_depth),
            (32, 33)
        );
        assert!(hardware(json!(0)).unwrap_err().contains("body_flit"));
        assert!(hardware(json!(70_000)).is_err());
    }

    #[test]
    fn chiplets_mixing_dram_and_cores_are_rejected() {
        let mixed = hardware_with(
            json!({"dram": [0], "core": [1]}),
            json!({"x": [2], "y": [1]}),
        );
        assert!(mixed.unwrap_err().contains("both DRAM and cores"));
        let mixed_in_lower_right = hardware_with(
            json!({"dram": [0, 5], "core": [1, 4]}),
            json!({"x": [1, 2], "y": [1, 1]}),
        );
        assert!(
            mixed_in_lower_right
                .unwrap_err()
                .contains("column 1, row 1 has both")
        );
        let with_empty_chiplet = hardware_with(
            json!({"dram": [0], "core": [1]}),
            json!({"x": [1, 1, 1], "y": [1]}),
        );
        assert!(with_empty_chiplet.is_ok());
    }

    #[test]
    fn a_group_needing_more_sram_per_core_than_available_is_rejected() {
        let case: Case = serde_json::from_value(json!({
            "hardware": {
                "mapping": {"dram": [0], "core": [1]},
                "clock_period_ns": {"noc": 1, "nop": 1, "core": 0.25, "dram": 1},
                "cut": {"x": [1, 1], "y": [1]}
            },
            "layer_groups": [{
                "id": "large",
                "nodes": {
                    "activation": {
                        "kind": "input", "axes": "ab", "shape": [1024, 1024],
                        "placement": {"routers": [0]}
                    },
                    "matrix": {
                        "kind": "weight", "axes": "bc", "shape": [1024, 1024],
                        "placement": {"routers": [0]}
                    },
                    "product": {
                        "kind": "compute", "einsum": "ab,bc->ac",
                        "inputs": ["activation", "matrix"],
                        "placement": {"routers": [1]}
                    }
                }
            }]
        }))
        .unwrap();
        let error = case.prepare(None).err().unwrap();
        assert!(error.contains("bytes of SRAM"), "{error}");
    }

    #[test]
    fn compute_sram_accesses_follow_a_32_by_32_weight_stationary_array() {
        let single_core_group = |einsum: &str, operands: &[(&str, &[usize])]| -> (u64, u64) {
            let mut nodes = serde_json::Map::new();
            for (index, (axes, shape)) in operands.iter().enumerate() {
                nodes.insert(
                    format!("operand_{index}"),
                    json!({"kind": "input", "axes": axes, "shape": shape, "placement": {"routers": [0]}}),
                );
            }
            nodes.insert(
                "result".into(),
                json!({
                    "kind": "compute", "einsum": einsum,
                    "inputs": (0..operands.len()).map(|index| format!("operand_{index}")).collect::<Vec<_>>(),
                    "placement": {"routers": [1]}
                }),
            );
            let case: Case = serde_json::from_value(json!({
                "hardware": {
                    "mapping": {"dram": [0], "core": [1]},
                    "clock_period_ns": {"noc": 1, "nop": 1, "core": 1, "dram": 1},
                    "cut": {"x": [1, 1], "y": [1]}
                },
                "layer_groups": [{"id": "A", "nodes": nodes}]
            }))
            .unwrap();
            let group = case.prepare(None).unwrap().1.remove(0);
            (group.sram_reads, group.sram_writes)
        };
        // Expected values come from the term project's pass_info generator for the same tiles.
        assert_eq!(
            single_core_group("ab,bc->ac", &[("ab", &[128, 1000]), ("bc", &[1000, 150])]),
            (45_760, 20_480)
        );
        assert_eq!(
            single_core_group("ab,bc->ac", &[("ab", &[128, 1024]), ("bc", &[1024, 16])]),
            (8_704, 4_096)
        );
        assert_eq!(
            single_core_group(
                "hsd,hdt->hst",
                &[("hsd", &[8, 64, 64]), ("hdt", &[8, 64, 64])]
            ),
            (5_120, 2_048)
        );
        assert_eq!(
            single_core_group("ab,ab->ab", &[("ab", &[128, 256]), ("ab", &[128, 256])]),
            (2_048, 1_024)
        );
        assert_eq!(
            single_core_group("ab->ab", &[("ab", &[128, 256])]),
            (1_024, 1_024)
        );
    }
}
