use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

use crate::config::{ComputeOperation, Pass, Traffic};
use crate::model::component::Kind;

pub(crate) mod case;

type Tile = Vec<(usize, usize)>;

struct Node {
    einsum_equation: String,
    kind: Kind,
    input_edges: Vec<String>,
    output_edges: Vec<String>,
    alignment: BTreeMap<u8, usize>,
}

struct Edge {
    source_node: String,
    target_node: String,
    tensor_ref: String,
    transform_chain: Option<TransformChain>,
}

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
    is_weight: bool,
}

struct Graph {
    nodes: BTreeMap<String, Node>,
    edges: BTreeMap<String, Edge>,
    tensors: BTreeMap<String, Tensor>,
}

impl Graph {
    fn shape_of_tensor_on_edge(&self, edge_name: &str) -> Option<&[usize]> {
        let edge = self.edges.get(edge_name)?;
        self.tensors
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
pub(crate) struct GroupPlan {
    pub id: String,
    pub pass: Pass,
    pub mac_count: u64,
    pub operations: u64,
    pub sram_reads: u64,
    pub sram_writes: u64,
    pub sram_capacity: u64,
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

fn axis_partition(length: usize, parts: usize, index: usize, alignment: usize) -> (usize, usize) {
    let units = length / alignment;
    let boundary = |i: usize| (i * (units / parts) + i.min(units % parts)) * alignment;
    (boundary(index), boundary(index + 1))
}

impl Node {
    fn alignment(&self, axis: u8) -> usize {
        self.alignment.get(&axis).copied().unwrap_or(1)
    }
}

fn dimensions(shape: &[usize], mut flat: usize) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    for (position, &extent) in index.iter_mut().zip(shape).rev() {
        *position = flat % extent;
        flat /= extent;
    }
    index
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
                let lo = dimensions(old_shape, flatten(false));
                let hi = dimensions(old_shape, flatten(true));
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
        let target = &partitions[&edge.target_node];
        if graph.tensors[&edge.tensor_ref].is_weight {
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
        let mut required_tiles_in_partition_order = Vec::new();
        for (flat, &router) in target.router_ids.iter().enumerate() {
            let index = dimensions(&target.partition_dims, flat);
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
        let shape = &graph.tensors[&tensor].shape;
        let part = &partitions[&source];
        let mut owned_tiles_in_partition_order = Vec::new();
        for (flat, &router) in part.router_ids.iter().enumerate() {
            let index = dimensions(&part.partition_dims, flat);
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
                let index = dimensions(&lengths, cell);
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

/// SRAM reads and writes of one compute tile in 32-byte accesses, on a 32x32 MAC array that keeps the
/// second operand in place: each row, 32-wide column block and 32-deep K block reads an input and a
/// partial sum and writes the sum; without a contracted axis, each operand is read and the output written.
fn compute_sram_accesses(
    operands: &[&[u8]],
    output: &[u8],
    volume: impl Fn(&[u8]) -> u64,
) -> (u64, u64) {
    let (rows, columns) = output.split_last().map_or((1, 1), |(last, leading)| {
        (volume(leading), volume(&[*last]).div_ceil(32))
    });
    let blocks = rows * columns;
    let contracted: Vec<u8> = operands[0]
        .iter()
        .copied()
        .filter(|axis| !output.contains(axis))
        .collect();
    if contracted.is_empty() {
        return (operands.len() as u64 * blocks, blocks);
    }
    let k_blocks = volume(&contracted).div_ceil(32);
    let second = operands.get(1).map_or(0, |operand| {
        let kept: Vec<u8> = operand
            .iter()
            .copied()
            .filter(|axis| output.contains(axis))
            .collect();
        volume(&kept)
    });
    ((2 * blocks + second) * k_blocks, blocks * k_blocks)
}

fn assign_compute_tiles(
    graph: &Graph,
    partitions: &BTreeMap<String, Partition>,
    plan: &mut GroupPlan,
) -> Result<(), String> {
    let mut largest_slots = [0; 3];
    for (name, node) in &graph.nodes {
        if node.kind != Kind::Core {
            continue;
        }
        let part = &partitions[name];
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
            let indices = dimensions(&part.partition_dims, flat);
            for (axis, &letter) in output.iter().enumerate() {
                let (lo, hi) = axis_partition(
                    *sizes.get(&letter).ok_or("missing einsum dimension")?,
                    part.partition_dims[axis],
                    indices[axis],
                    1,
                );
                extent.insert(letter, hi - lo);
            }
            let volume = |letters: &[u8]| letters.iter().map(|c| extent[c] as u64).product::<u64>();
            let ops = extent.values().map(|&v| v as u64).product();
            plan.mac_count += ops;
            plan.pass
                .compute_operations
                .push(ComputeOperation { core: router, ops });
            let slots = [
                2 * volume(operands[0]),
                2 * operands.get(1).map_or(0, |operand| volume(operand)),
                2 * volume(output),
            ];
            for (largest, size) in largest_slots.iter_mut().zip(slots) {
                *largest = (*largest).max(size);
            }
            let (reads, writes) = compute_sram_accesses(&operands, output, volume);
            plan.sram_reads += reads;
            plan.sram_writes += writes;
        }
    }
    plan.sram_capacity = largest_slots.iter().sum();
    Ok(())
}
