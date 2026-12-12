use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use crate::config::{ComputeOperation, Hardware, Pass, Traffic};
use crate::model::component::Kind;
use crate::nlohmann_json_access::{
    at_like_nlohmann, get_integer_array_like_nlohmann, get_integer_like_nlohmann,
    get_integer_treating_null_as_zero, get_string_array_like_nlohmann, get_string_like_nlohmann,
    get_string_map_treating_null_as_empty, index_or_null_like_nlohmann,
};

type Tile = Vec<(usize, usize)>;

struct Node {
    einsum_equation: String,
    resource_type: String,
    input_edges: Vec<String>,
    output_edges: Vec<String>,
    partition_constraints: Option<BTreeMap<String, String>>,
    ops: Option<u64>,
}

struct Edge {
    edge_id: String,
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

struct Tensor {
    shape: Vec<usize>,
}

struct TensorRegistry {
    tensors: BTreeMap<String, Tensor>,
}

struct Graph {
    nodes: BTreeMap<String, Node>,
    edges: BTreeMap<String, Edge>,
    tensor_registry: TensorRegistry,
}

fn string_field_or_empty(object: &Value, key: &str) -> String {
    object[key].as_str().unwrap_or_default().to_owned()
}

fn string_list_field_or_empty(object: &Value, key: &str) -> Vec<String> {
    object[key]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn unsigned_list_field_or_empty(object: &Value, key: &str) -> Vec<usize> {
    object[key]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| get_integer_like_nlohmann(entry).ok())
                .map(|value| value as usize)
                .collect()
        })
        .unwrap_or_default()
}

impl Graph {
    fn build_leniently_from_layer_group(layer_group: &Value) -> Result<Self, String> {
        let empty = serde_json::Map::new();
        let object_entries =
            |value: &Value| value.as_object().unwrap_or(&empty).clone().into_iter();
        let nodes = object_entries(&layer_group["nodes"])
            .map(|(key, node)| {
                let partition_constraints =
                    node["partition_constraints"].as_object().map(|rules| {
                        rules
                            .iter()
                            .filter_map(|(axis, rule)| {
                                Some((axis.clone(), rule.as_str()?.to_owned()))
                            })
                            .collect()
                    });
                let built = Node {
                    einsum_equation: string_field_or_empty(&node, "einsum_equation"),
                    resource_type: string_field_or_empty(&node, "resource_type"),
                    input_edges: string_list_field_or_empty(&node, "input_edges"),
                    output_edges: string_list_field_or_empty(&node, "output_edges"),
                    partition_constraints,
                    ops: get_integer_like_nlohmann(&node["ops"])
                        .ok()
                        .map(|ops| ops as u64),
                };
                (key, built)
            })
            .collect();
        let mut edges = BTreeMap::new();
        for (key, edge) in object_entries(&layer_group["edges"]) {
            let transform_chain = match &edge["transform_chain"] {
                Value::Null => None,
                chain => {
                    Some(serde_json::from_value(chain.clone()).map_err(|error| error.to_string())?)
                }
            };
            edges.insert(
                key,
                Edge {
                    edge_id: string_field_or_empty(&edge, "edge_id"),
                    source_node: string_field_or_empty(&edge, "source_node"),
                    target_node: string_field_or_empty(&edge, "target_node"),
                    tensor_ref: string_field_or_empty(&edge, "tensor_ref"),
                    transform_chain,
                },
            );
        }
        let tensors = object_entries(&layer_group["tensor_registry"]["tensors"])
            .map(|(key, tensor)| {
                (
                    key,
                    Tensor {
                        shape: unsigned_list_field_or_empty(&tensor, "shape"),
                    },
                )
            })
            .collect();
        Ok(Self {
            nodes,
            edges,
            tensor_registry: TensorRegistry { tensors },
        })
    }

    fn shape_of_tensor_on_edge(&self, edge_name: &str) -> Option<&[usize]> {
        let edge = self.edges.get(edge_name)?;
        self.tensor_registry
            .tensors
            .get(&edge.tensor_ref)
            .map(|tensor| tensor.shape.as_slice())
    }
}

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
    pub error_reported_after_generation_message: Option<String>,
}

fn merge_tiles_on_same_router_into_bounding_box(
    tiles_in_partition_order: Vec<(usize, Tile)>,
) -> Vec<(usize, Tile)> {
    let mut merged: Vec<(usize, Tile)> = Vec::new();
    for (router, tile) in tiles_in_partition_order {
        match merged.iter_mut().find(|(existing, _)| *existing == router) {
            Some((_, bounding_box)) => {
                for ((low, high), (tile_low, tile_high)) in bounding_box.iter_mut().zip(tile) {
                    *low = (*low).min(tile_low);
                    *high = (*high).max(tile_high);
                }
            }
            None => merged.push((router, tile)),
        }
    }
    merged
}

fn tensor_is_treated_as_weight_by_reference(tensor_ref: &str) -> bool {
    tensor_ref.contains("weight")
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
            || tensor_is_treated_as_weight_by_reference(&edge.tensor_ref)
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
            .and_then(|e| graph.shape_of_tensor_on_edge(e))
            .unwrap_or(shape);
        let order = operand_order(output, operand);
        let mut required_tiles_in_partition_order = Vec::new();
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
            required_tiles_in_partition_order.push((router, required));
        }
        let entry = requirements
            .entry((edge.tensor_ref.clone(), edge.source_node.clone()))
            .or_default();
        for (router, tile) in
            merge_tiles_on_same_router_into_bounding_box(required_tiles_in_partition_order)
        {
            entry.push(TileRequirement { router, tile });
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
        let mut owned_tiles_in_partition_order = Vec::new();
        for (flat, &router) in part.router_ids.iter().enumerate() {
            let index = dimensions(&part.partition_dims, &axes, flat);
            let mut owned_tile = Vec::new();
            for (axis, &part_count) in part.partition_dims.iter().enumerate() {
                owned_tile.push(axis_partition(
                    *shape.get(axis).ok_or("invalid source shape")?,
                    part_count,
                    index[axis],
                    node.alignment(letters.as_bytes()[axis]),
                ));
            }
            owned_tiles_in_partition_order.push((router, owned_tile));
        }
        for (router, owned_tile) in
            merge_tiles_on_same_router_into_bounding_box(owned_tiles_in_partition_order)
        {
            if requirements
                .iter()
                .any(|req| req.tile.len() < owned_tile.len())
            {
                return Err("invalid consumer rank".into());
            }
            let requirements_overlapping_owned_tile = requirements
                .iter()
                .filter(|req| {
                    owned_tile
                        .iter()
                        .zip(&req.tile)
                        .all(|(&(lo, hi), &(a, b))| a < hi && lo < b)
                })
                .collect::<Vec<_>>();
            let mut cuts = Vec::new();
            for (axis, &(lo, hi)) in owned_tile.iter().enumerate() {
                let mut endpoints = BTreeSet::from([lo, hi]);
                for req in &requirements_overlapping_owned_tile {
                    let (a, b) = req.tile[axis];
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
                    tile_ranges: piece
                        .iter()
                        .enumerate()
                        .map(|(dimension, (lo, hi))| (dimension, *lo as u64, *hi as u64))
                        .collect(),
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
            let Some(edge) = graph.edges.get(edge_name) else {
                continue;
            };
            for (&letter, &extent) in letters.iter().zip(operand_shape(graph, edge)?) {
                sizes.entry(letter).or_insert(extent);
            }
        }
        for e in &node.output_edges {
            if let Some(shape) = graph.shape_of_tensor_on_edge(e) {
                sizes.extend(output.iter().copied().zip(shape.iter().copied()));
            }
        }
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
                ..ComputeOperation::default()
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

fn report_first_operand_without_matching_edge_like_reference(
    graph: &Graph,
    partitions: &BTreeMap<String, Partition>,
) -> Result<(), String> {
    for (name, node) in &graph.nodes {
        if node.resource_type != "core" {
            continue;
        }
        let Some(partition) = partitions.get(name) else {
            continue;
        };
        let Some((inputs, output)) = node.einsum_equation.split_once("->") else {
            continue;
        };
        let operands = inputs.split(',').collect::<Vec<_>>();
        let first_operand_shape = node
            .input_edges
            .first()
            .and_then(|edge_name| {
                graph
                    .edges
                    .get(edge_name)
                    .filter(|edge| &edge.edge_id == edge_name)
            })
            .map(|edge| operand_shape(graph, edge))
            .transpose()?
            .unwrap_or(&[]);
        for (dimension_index, letter) in operands[0].bytes().enumerate() {
            if output.as_bytes().contains(&letter) || dimension_index < first_operand_shape.len() {
                continue;
            }
            eprintln!(
                "❌ ERROR: dim_idx={dimension_index} >= input.size()={}",
                first_operand_shape.len()
            );
            eprintln!(
                "❌ Core ID: {}",
                partition.router_ids.first().copied().unwrap_or_default()
            );
            eprintln!(
                "❌ Einsum: {} x {} = {output}",
                operands[0],
                operands.get(1).copied().unwrap_or_default()
            );
            return Err(json_error("Index out of bounds in input array".into()));
        }
    }
    Ok(())
}

fn json_error(message: String) -> String {
    format!("Error parsing JSON files: {message}")
}

fn placement_entry_resolving_tensor_reference<'a>(
    placement: &'a Value,
    group: &str,
    field: &str,
    name: &str,
) -> Result<&'a Value, String> {
    let entry = index_or_null_like_nlohmann(
        index_or_null_like_nlohmann(index_or_null_like_nlohmann(placement, group)?, field)?,
        name,
    )?;
    if field != "tensor_nodes" || entry["is_reference"] != true {
        return Ok(entry);
    }
    let source_group = entry["source_group"].as_str().unwrap_or_default();
    let source_group_key = if source_group.starts_with("layer_group_") {
        source_group.to_owned()
    } else {
        format!("layer_group_{source_group}")
    };
    index_or_null_like_nlohmann(
        index_or_null_like_nlohmann(
            index_or_null_like_nlohmann(placement, &source_group_key)?,
            field,
        )?,
        name,
    )
}

fn read_shape_of_representative_edge_like_reference(
    node: &Value,
    edges: &Value,
    tensors: &Value,
) -> Result<Option<Vec<i64>>, String> {
    let output_edges = get_string_array_like_nlohmann(at_like_nlohmann(node, "output_edges")?)?;
    let representative_edge = if output_edges.is_empty() {
        get_string_array_like_nlohmann(at_like_nlohmann(node, "input_edges")?)?
            .into_iter()
            .next()
    } else {
        output_edges.into_iter().next()
    };
    let Some(edge_name) = representative_edge else {
        return Ok(None);
    };
    let edge = at_like_nlohmann(edges, &edge_name)?;
    let edge_id = get_string_like_nlohmann(at_like_nlohmann(edge, "edge_id")?)?;
    let tensor_ref = get_string_like_nlohmann(index_or_null_like_nlohmann(
        index_or_null_like_nlohmann(edges, &edge_id)?,
        "tensor_ref",
    )?)?;
    let shape = get_integer_array_like_nlohmann(index_or_null_like_nlohmann(
        index_or_null_like_nlohmann(tensors, &tensor_ref)?,
        "shape",
    )?)?;
    Ok(Some(shape))
}

fn read_every_edge_like_reference_pass_generation(
    layer_group: &Value,
    placement: &Value,
    group: &str,
) -> Result<(), String> {
    let nodes = index_or_null_like_nlohmann(layer_group, "nodes")?;
    let edges = index_or_null_like_nlohmann(layer_group, "edges")?;
    let tensors = index_or_null_like_nlohmann(
        index_or_null_like_nlohmann(layer_group, "tensor_registry")?,
        "tensors",
    )?;
    let Value::Object(edge_entries) = edges else {
        return Ok(());
    };
    for edge in edge_entries.values() {
        get_string_like_nlohmann(at_like_nlohmann(edge, "edge_id")?)?;
        let source = get_string_like_nlohmann(at_like_nlohmann(edge, "source_node")?)?;
        let target = get_string_like_nlohmann(at_like_nlohmann(edge, "target_node")?)?;
        let tensor_ref = get_string_like_nlohmann(at_like_nlohmann(edge, "tensor_ref")?)?;
        let mut resource_types = Vec::new();
        for (node_name, node_is_target) in [(&source, false), (&target, true)] {
            let node = index_or_null_like_nlohmann(nodes, node_name)?;
            get_string_like_nlohmann(at_like_nlohmann(node, "operation_type")?)?;
            resource_types.push(get_string_like_nlohmann(at_like_nlohmann(
                node,
                "resource_type",
            )?)?);
            if node_is_target {
                index_or_null_like_nlohmann(node, "input_edges")?;
            }
            get_string_like_nlohmann(at_like_nlohmann(node, "einsum_equation")?)?;
            get_string_map_treating_null_as_empty(at_like_nlohmann(
                node,
                "partition_constraints",
            )?)?;
        }
        get_integer_array_like_nlohmann(at_like_nlohmann(
            index_or_null_like_nlohmann(tensors, &tensor_ref)?,
            "shape",
        )?)?;
        index_or_null_like_nlohmann(edge, "transform_chain")?;
        for (node_name, resource_type) in
            [(&source, &resource_types[0]), (&target, &resource_types[1])]
        {
            let field = if resource_type == "core" {
                "compute_nodes"
            } else {
                "tensor_nodes"
            };
            let entry =
                placement_entry_resolving_tensor_reference(placement, group, field, node_name)?;
            get_integer_array_like_nlohmann(at_like_nlohmann(entry, "router_ids")?)?;
            get_integer_array_like_nlohmann(at_like_nlohmann(entry, "partition_dims")?)?;
        }
    }
    Ok(())
}

fn read_ops_of_every_node_like_reference(layer_group: &Value) -> Result<(), String> {
    let nodes = index_or_null_like_nlohmann(layer_group, "nodes")?;
    let Value::Object(node_entries) = nodes else {
        return Ok(());
    };
    for node in node_entries.values() {
        get_integer_treating_null_as_zero(at_like_nlohmann(node, "ops")?)?;
    }
    Ok(())
}

pub fn generate(
    graph_value: Value,
    placement: &Value,
    group: &str,
    hardware: &Hardware,
) -> Result<Generated, String> {
    let nodes_value = index_or_null_like_nlohmann(&graph_value, "nodes").map_err(json_error)?;
    let edges_value = index_or_null_like_nlohmann(&graph_value, "edges").map_err(json_error)?;
    let tensors_value = index_or_null_like_nlohmann(&graph_value, "tensor_registry")
        .and_then(|registry| index_or_null_like_nlohmann(registry, "tensors"))
        .map_err(json_error)?;
    let empty = serde_json::Map::new();
    let node_entries = nodes_value.as_object().unwrap_or(&empty);
    let mut partitions = BTreeMap::new();
    let mut occupied = BTreeSet::new();
    for node in node_entries.values() {
        let name = at_like_nlohmann(node, "node_id")
            .and_then(get_string_like_nlohmann)
            .map_err(json_error)?;
        let resource_type = at_like_nlohmann(node, "resource_type")
            .and_then(get_string_like_nlohmann)
            .map_err(json_error)?;
        let is_core = resource_type == "core";
        let field = if is_core {
            "compute_nodes"
        } else {
            "tensor_nodes"
        };
        let entry = if is_core {
            index_or_null_like_nlohmann(placement, group)
                .and_then(|group_entry| index_or_null_like_nlohmann(group_entry, field))
                .and_then(|field_entry| index_or_null_like_nlohmann(field_entry, &name))
                .map_err(json_error)?
        } else {
            placement_entry_resolving_tensor_reference(placement, group, field, &name)
                .map_err(json_error)?
        };
        let router_ids = index_or_null_like_nlohmann(entry, "router_ids")
            .and_then(get_integer_array_like_nlohmann)
            .map_err(json_error)?;
        if router_ids.contains(&-1) {
            println!(
                "  ⚠️  {} node \"{}\" has unassigned router_ids (-1), skipping",
                if is_core { "Compute" } else { "Tensor" },
                name
            );
            continue;
        }
        let router_ids = router_ids
            .into_iter()
            .map(|id| id as usize)
            .collect::<Vec<_>>();
        if is_core {
            for &id in &router_ids {
                let kind = hardware.kinds.get(id).ok_or("router outside grid")?;
                if *kind != Kind::Core || !occupied.insert(id) {
                    return Err(format!(
                        "Error: node \"{name}\" is mapped to router {id} which is {}.",
                        if *kind != Kind::Core {
                            "not a core"
                        } else {
                            "already mapped to another compute node"
                        }
                    ));
                }
            }
        }
        let partition_dims = index_or_null_like_nlohmann(entry, "partition_dims")
            .and_then(get_integer_array_like_nlohmann)
            .map_err(json_error)?
            .into_iter()
            .map(|dimension| dimension as usize)
            .collect::<Vec<_>>();
        if resource_type == "dram" {
            for &id in &router_ids {
                let kind = hardware.kinds.get(id).ok_or("router outside grid")?;
                if *kind != Kind::Dram {
                    return Err(format!(
                        "Error: node \"{name}\" is mapped to router {id} which is not a dram."
                    ));
                }
            }
        }
        let count = partition_dims
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("partition size overflow")?;
        if count != router_ids.len() {
            return Err(format!(
                "Error: node \"{name}\" is partitioned into {} parts, but partition_dims imply {count} parts.",
                router_ids.len()
            ));
        }
        let einsum_equation = at_like_nlohmann(node, "einsum_equation")
            .and_then(get_string_like_nlohmann)
            .map_err(json_error)?;
        let output_tensor_shape =
            read_shape_of_representative_edge_like_reference(node, edges_value, tensors_value)
                .map_err(json_error)?;
        let partition_constraints = at_like_nlohmann(node, "partition_constraints")
            .and_then(get_string_map_treating_null_as_empty)
            .map_err(json_error)?;
        let (_, output) = einsum_equation.split_once("->").ok_or("invalid einsum")?;
        if partition_dims.len() != output.len() || count == 0 {
            return Err(format!("invalid partition dimensions for {name}"));
        }
        if let Some(shape) = output_tensor_shape {
            for (i, (&parts, &length)) in partition_dims.iter().zip(&shape).enumerate() {
                let length = length as usize;
                let axis = output.as_bytes()[i] as char;
                if parts > length {
                    return Err(format!(
                        "Error: dimension {i} of node {name} (size {length}) cannot be partitioned into {parts} parts."
                    ));
                }
                if let Some(rule) = partition_constraints.get(&axis.to_string()) {
                    if rule == "no_split" && parts > 1 {
                        return Err(format!(
                            "Error: dimension \"{axis}\" of node {name} is set to no_split but partitioned into {parts} parts."
                        ));
                    }
                    let alignment = if is_core {
                        rule.strip_prefix("aligned:")
                            .and_then(|alignment| alignment.parse().ok())
                            .unwrap_or(1)
                            .max(1)
                    } else {
                        1
                    };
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
            "  ✅ {name} ({resource_type}, routers={}, einsum={einsum_equation})",
            router_ids.len(),
        );
        partitions.insert(
            name,
            Partition {
                router_ids,
                partition_dims,
            },
        );
    }
    read_every_edge_like_reference_pass_generation(&graph_value, placement, group)
        .map_err(json_error)?;
    let graph = Graph::build_leniently_from_layer_group(&graph_value)?;
    let mut result = Generated {
        error_reported_after_generation_message: read_ops_of_every_node_like_reference(
            &graph_value,
        )
        .err()
        .map(json_error),
        ..Generated::default()
    };
    report_first_operand_without_matching_edge_like_reference(&graph, &partitions)?;
    result.operations = graph.nodes.values().fold(0u64, |total_operations, node| {
        total_operations.wrapping_add(node.ops.unwrap_or(0).wrapping_mul(2))
    });
    result.pass.traffic = generate_traffic(&graph, &partitions)?;
    assign_compute_tiles(&graph, &partitions, &mut result)?;
    Ok(result)
}
