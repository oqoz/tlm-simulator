use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use crate::config::{ComputeOperation, Hardware, Pass, Traffic};
use crate::model::component::Kind;

type Tile = Vec<(usize, usize)>;

#[derive(Deserialize)]
struct Node {
    einsum_equation: String,
    resource_type: String,
    #[serde(default)]
    input_edges: Vec<String>,
    #[serde(default)]
    output_edges: Vec<String>,
    #[serde(default)]
    partition_constraints: Option<BTreeMap<String, String>>,
    #[serde(default)]
    ops: Option<u64>,
}

#[derive(Deserialize)]
struct Edge {
    source_node: String,
    target_node: String,
    tensor_ref: String,
    transform_chain: Option<TransformChain>,
}

#[derive(Deserialize)]
struct TransformChain {
    ops: Vec<Transform>,
    shapes: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Transform {
    Reshape { target_shape: Vec<i64> },
    Transpose { permutation: Vec<usize> },
}

#[derive(Deserialize)]
struct Tensor {
    shape: Vec<usize>,
    #[serde(default)]
    is_weight: bool,
}

#[derive(Deserialize)]
struct TensorRegistry {
    tensors: BTreeMap<String, Tensor>,
}

#[derive(Deserialize)]
struct Graph {
    nodes: BTreeMap<String, Node>,
    edges: BTreeMap<String, Edge>,
    tensor_registry: TensorRegistry,
}

#[derive(Deserialize)]
struct Partition {
    router_ids: Vec<usize>,
    partition_dims: Vec<usize>,
}

struct TileRequirement {
    router: usize,
    tile: Tile,
}

#[derive(Default)]
pub struct Generated {
    pub pass: Pass,
    pub mac_count: u64,
    pub operations: u64,
    pub sram_reads: u64,
    pub sram_writes: u64,
    pub sram_capacity: u64,
}

fn axis_partition(length: usize, parts: usize, index: usize, alignment: usize) -> (usize, usize) {
    let units = length / alignment;
    let boundary = |i: usize| (i * (units / parts) + i.min(units % parts)) * alignment;
    (boundary(index), boundary(index + 1))
}

impl Node {
    fn alignment(&self, axis: u8) -> usize {
        if self.resource_type == "core" {
            self.partition_constraints
                .as_ref()
                .and_then(|rules| rules.get(&(axis as char).to_string()))
                .and_then(|s| s.strip_prefix("aligned:"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(1)
                .max(1)
        } else {
            1
        }
    }
}

fn dimensions(value: &[usize], order: &[usize], mut flat: usize) -> Vec<usize> {
    let mut index = vec![0; value.len()];
    for &axis in order.iter().rev() {
        index[axis] = flat % value[axis];
        flat /= value[axis];
    }
    index
}

fn operand_order(output: &[u8], operand: &[u8]) -> Vec<usize> {
    (0..output.len())
        .filter(|&i| !operand.contains(&output[i]))
        .chain(
            operand
                .iter()
                .filter_map(|c| output.iter().position(|o| o == c)),
        )
        .collect()
}

fn inverse_transform(mut tile: Tile, chain: &TransformChain) -> Option<Tile> {
    for (step, op) in chain.ops.iter().enumerate().rev() {
        match op {
            Transform::Transpose { permutation } => {
                let mut original = vec![(0, 0); tile.len()];
                for (&axis, &bounds) in permutation.iter().zip(&tile) {
                    *original.get_mut(axis)? = bounds;
                }
                tile = original;
            }
            Transform::Reshape { target_shape } => {
                if target_shape.contains(&-1) || tile.iter().any(|&(lo, hi)| hi <= lo) {
                    return None;
                }
                let new_shape = chain.shapes.get(step + 1)?;
                let old_shape = chain.shapes.get(step)?;
                let flatten = |upper: bool| {
                    tile.iter()
                        .zip(new_shape)
                        .fold(0, |flat, (&(lo, hi), &extent)| {
                            flat * extent + if upper { hi - 1 } else { lo }
                        })
                };
                let axes = (0..old_shape.len()).collect::<Vec<_>>();
                let lo = dimensions(old_shape, &axes, flatten(false));
                let hi = dimensions(old_shape, &axes, flatten(true));
                tile = lo
                    .into_iter()
                    .zip(hi)
                    .map(|(lo, hi)| (lo, hi + 1))
                    .collect();
            }
        }
    }
    Some(tile)
}

fn operand_shape<'a>(graph: &'a Graph, edge: &'a Edge) -> Result<&'a [usize], String> {
    if let Some(chain) = &edge.transform_chain {
        return chain
            .shapes
            .last()
            .map(Vec::as_slice)
            .ok_or("missing transform shape".into());
    }
    graph
        .tensor_registry
        .tensors
        .get(&edge.tensor_ref)
        .map(|t| t.shape.as_slice())
        .ok_or_else(|| format!("missing tensor {}", edge.tensor_ref))
}

fn require_tiles(
    graph: &Graph,
    partitions: &BTreeMap<String, Partition>,
) -> Result<BTreeMap<(String, String), Vec<TileRequirement>>, String> {
    let mut requirements = BTreeMap::<_, Vec<_>>::new();
    for (edge_name, edge) in &graph.edges {
        let Some(target) = partitions.get(&edge.target_node) else {
            continue;
        };
        if !partitions.contains_key(&edge.source_node)
            || graph.tensor_registry.tensors[&edge.tensor_ref].is_weight
        {
            continue;
        }
        let node = &graph.nodes[&edge.target_node];
        let (inputs, output) = node
            .einsum_equation
            .split_once("->")
            .ok_or("invalid einsum")?;
        let position = node
            .input_edges
            .iter()
            .position(|e| e == edge_name)
            .ok_or("missing input edge")?;
        let operand = inputs
            .split(',')
            .nth(position)
            .ok_or("missing operand")?
            .as_bytes();
        let output = output.as_bytes();
        let shape = operand_shape(graph, edge)?;
        let output_shape = node
            .output_edges
            .last()
            .map(|e| {
                graph.tensor_registry.tensors[&graph.edges[e].tensor_ref]
                    .shape
                    .as_slice()
            })
            .unwrap_or(shape);
        let order = operand_order(output, operand);
        for (flat, &router) in target.router_ids.iter().enumerate() {
            let index = dimensions(&target.partition_dims, &order, flat);
            let mut required = Vec::new();
            for (&axis, &extent) in operand.iter().zip(shape) {
                let bounds = if let Some(i) = output.iter().position(|&c| c == axis) {
                    axis_partition(
                        *output_shape.get(i).ok_or("invalid output shape")?,
                        target.partition_dims[i],
                        index[i],
                        node.alignment(axis),
                    )
                } else {
                    (0, extent)
                };
                required.push(bounds);
            }
            if let Some(chain) = &edge.transform_chain {
                let Some(tile) = inverse_transform(required, chain) else {
                    continue;
                };
                required = tile;
            }
            requirements
                .entry((edge.tensor_ref.clone(), edge.source_node.clone()))
                .or_default()
                .push(TileRequirement {
                    router,
                    tile: required,
                });
        }
    }
    Ok(requirements)
}

fn generate_traffic(
    graph: &Graph,
    partitions: &BTreeMap<String, Partition>,
) -> Result<Vec<Traffic>, String> {
    let mut traffic = Vec::new();
    for ((tensor, source), requirements) in require_tiles(graph, partitions)? {
        let node = &graph.nodes[&source];
        let (_, letters) = node
            .einsum_equation
            .split_once("->")
            .ok_or("invalid einsum")?;
        let shape = &graph.tensor_registry.tensors[&tensor].shape;
        let part = &partitions[&source];
        let axes = (0..part.partition_dims.len()).collect::<Vec<_>>();
        for (flat, &router) in part.router_ids.iter().enumerate() {
            let index = dimensions(&part.partition_dims, &axes, flat);
            let mut cuts = Vec::new();
            for (axis, &part_count) in part.partition_dims.iter().enumerate() {
                let (lo, hi) = axis_partition(
                    *shape.get(axis).ok_or("invalid source shape")?,
                    part_count,
                    index[axis],
                    node.alignment(letters.as_bytes()[axis]),
                );
                let mut endpoints = BTreeSet::from([lo, hi]);
                for req in &requirements {
                    let &(a, b) = req.tile.get(axis).ok_or("invalid consumer rank")?;
                    endpoints.extend([a, b].into_iter().filter(|x| &lo < x && x < &hi));
                }
                cuts.push(endpoints.into_iter().collect::<Vec<_>>());
            }
            let lengths = cuts.iter().map(|axis| axis.len() - 1).collect::<Vec<_>>();
            for cell in 0..lengths.iter().product() {
                let index = dimensions(&lengths, &axes, cell);
                let piece = index
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| (cuts[i][j], cuts[i][j + 1]))
                    .collect::<Tile>();
                let destinations = requirements
                    .iter()
                    .filter(|r| {
                        r.tile
                            .iter()
                            .zip(&piece)
                            .all(|(&(a, b), &(lo, hi))| a <= lo && hi <= b)
                    })
                    .map(|r| r.router)
                    .collect::<BTreeSet<_>>();
                if destinations.is_empty() {
                    continue;
                }
                let bytes = piece.iter().map(|(lo, hi)| (hi - lo) as u64).product();
                traffic.push(Traffic {
                    flow_id: None,
                    src: router,
                    tensor_id: tensor.clone(),
                    dst_list: destinations.into_iter().collect(),
                    bytes,
                });
            }
        }
    }
    traffic.sort_by(|a, b| (&a.tensor_id, a.src).cmp(&(&b.tensor_id, b.src)));
    for (id, flow) in traffic.iter_mut().enumerate() {
        flow.flow_id = Some(id as i64);
    }
    Ok(traffic)
}

fn assign_compute_tiles(
    graph: &Graph,
    partitions: &BTreeMap<String, Partition>,
    generated: &mut Generated,
) -> Result<(), String> {
    let mut largest_slots = [0; 3];
    for (name, node) in &graph.nodes {
        if node.resource_type != "core" {
            continue;
        }
        let Some(part) = partitions.get(name) else {
            continue;
        };
        let (inputs, output) = node
            .einsum_equation
            .split_once("->")
            .ok_or("invalid einsum")?;
        let operands = inputs.split(',').map(str::as_bytes).collect::<Vec<_>>();
        let output = output.as_bytes();
        let mut sizes = BTreeMap::new();
        for (edge_name, letters) in node.input_edges.iter().zip(&operands) {
            for (&letter, &extent) in letters
                .iter()
                .zip(operand_shape(graph, &graph.edges[edge_name])?)
            {
                sizes.entry(letter).or_insert(extent);
            }
        }
        for e in &node.output_edges {
            sizes.extend(
                output.iter().copied().zip(
                    graph.tensor_registry.tensors[&graph.edges[e].tensor_ref]
                        .shape
                        .iter()
                        .copied(),
                ),
            );
        }
        generated.operations += node.ops.unwrap_or(0) * 2;
        for (flat, &router) in part.router_ids.iter().enumerate() {
            let mut extent = sizes.clone();
            for (axis, &letter) in output.iter().enumerate() {
                let order = operands
                    .iter()
                    .find(|op| op.contains(&letter))
                    .map(|op| operand_order(output, op))
                    .unwrap_or_else(|| (0..output.len()).collect());
                let index = dimensions(&part.partition_dims, &order, flat);
                let (lo, hi) = axis_partition(
                    *sizes.get(&letter).ok_or("missing einsum dimension")?,
                    part.partition_dims[axis],
                    index[axis],
                    1,
                );
                extent.insert(letter, hi - lo);
            }
            let volume = |letters: &[u8]| letters.iter().map(|c| extent[c] as u64).product::<u64>();
            let ops = extent.values().map(|&v| v as u64).product();
            generated.mac_count += ops;
            generated.pass.compute_operations.push(ComputeOperation {
                core: router,
                ops,
                node: name.clone(),
            });
            let slots = [
                2 * volume(operands[0]),
                2 * operands.get(1).map_or(0, |operand| volume(operand)),
                2 * volume(output),
            ];
            for (largest, size) in largest_slots.iter_mut().zip(slots) {
                *largest = (*largest).max(size);
            }
            if operands.len() == 2 && extent.keys().any(|c| !output.contains(c)) {
                let second = operands[1]
                    .iter()
                    .copied()
                    .filter(|c| !(operands[0].contains(c) && output.contains(c)))
                    .collect::<Vec<_>>();
                generated.sram_reads += volume(operands[0]).div_ceil(32)
                    * 2
                    * (extent[output.last().ok_or("empty output")?] as u64 / 32)
                    + volume(&second).div_ceil(32);
            }
            generated.sram_writes += 1;
        }
    }
    generated.sram_capacity = largest_slots.iter().sum();
    Ok(())
}

pub fn generate(
    graph_value: Value,
    placement: &Value,
    group: &str,
    hardware: &Hardware,
) -> Result<Generated, String> {
    let graph: Graph = serde_json::from_value(graph_value).map_err(|e| e.to_string())?;
    let mut partitions = BTreeMap::new();
    let mut occupied = BTreeSet::new();
    for (name, node) in &graph.nodes {
        let field = if node.resource_type == "core" {
            "compute_nodes"
        } else {
            "tensor_nodes"
        };
        let mut entry = &placement[group][field][name];
        if entry["is_reference"] == true {
            let source = entry["source_group"].as_str().unwrap_or_default();
            let source = if source.starts_with("layer_group_") {
                source.into()
            } else {
                format!("layer_group_{source}")
            };
            entry = &placement[source][field][name];
        }
        if entry.is_null() {
            return Err("Error parsing JSON files: [json.exception.type_error.302] type must be array, but is null".into());
        }
        if entry["router_ids"]
            .as_array()
            .is_some_and(|ids| ids.contains(&(-1).into()))
        {
            println!(
                "  ⚠️  {} node \"{}\" has unassigned router_ids (-1), skipping",
                if field == "compute_nodes" {
                    "Compute"
                } else {
                    "Tensor"
                },
                name
            );
            continue;
        }
        let part: Partition = serde_json::from_value(entry.clone()).map_err(|e| e.to_string())?;
        let count = part
            .partition_dims
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("partition size overflow")?;
        let (_, output) = node
            .einsum_equation
            .split_once("->")
            .ok_or("invalid einsum")?;
        if count != part.router_ids.len() {
            return Err(format!(
                "Error: node \"{name}\" is partitioned into {} parts, but partition_dims imply {count} parts.",
                part.router_ids.len()
            ));
        }
        if part.partition_dims.len() != output.len() || count == 0 {
            return Err(format!("invalid partition dimensions for {name}"));
        }
        for &id in &part.router_ids {
            let kind = hardware.kinds.get(id).ok_or("router outside grid")?;
            if node.resource_type == "core" && (*kind != Kind::Core || !occupied.insert(id)) {
                return Err(format!(
                    "Error: node \"{name}\" is mapped to router {id} which is {}.",
                    if *kind != Kind::Core {
                        "not a core"
                    } else {
                        "already mapped to another compute node"
                    }
                ));
            }
            if node.resource_type == "dram" && *kind != Kind::Dram {
                return Err(format!(
                    "Error: node \"{name}\" is mapped to router {id} which is not a dram."
                ));
            }
        }
        let output_shape = node
            .output_edges
            .last()
            .or_else(|| node.input_edges.first())
            .and_then(|edge| graph.edges.get(edge))
            .and_then(|edge| graph.tensor_registry.tensors.get(&edge.tensor_ref));
        if let Some(tensor) = output_shape {
            for (i, (&parts, &length)) in part.partition_dims.iter().zip(&tensor.shape).enumerate()
            {
                let axis = output.as_bytes()[i] as char;
                if parts > length {
                    return Err(format!(
                        "Error: dimension {i} of node {name} (size {length}) cannot be partitioned into {parts} parts."
                    ));
                }
                if let Some(rule) = node
                    .partition_constraints
                    .as_ref()
                    .and_then(|rules| rules.get(&axis.to_string()))
                {
                    if rule == "no_split" && parts > 1 {
                        return Err(format!(
                            "Error: dimension \"{axis}\" of node {name} is set to no_split but partitioned into {parts} parts."
                        ));
                    }
                    let alignment = node.alignment(axis as u8);
                    if parts > 1 && length / parts < alignment {
                        return Err(format!(
                            "Error: dimension \"{axis}\" of node {name} is set to aligned:{alignment} but partitioned into {parts} parts with size {length}/{parts}={}.",
                            length / parts
                        ));
                    }
                }
            }
        }
        println!(
            "  ✅ {name} ({}, routers={}, einsum={})",
            node.resource_type,
            part.router_ids.len(),
            node.einsum_equation
        );
        partitions.insert(name.clone(), part);
    }
    let mut result = Generated::default();
    result.pass.traffic = generate_traffic(&graph, &partitions)?;
    assign_compute_tiles(&graph, &partitions, &mut result)?;
    Ok(result)
}
