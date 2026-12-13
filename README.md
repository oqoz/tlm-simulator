# TLM Simulator

Transaction Level Modeling Simulator - *Written in [Rust](https://rust-lang.org/)*

## 1. About

The hardware configuration defines a 2D mesh and maps cores and DRAM to routers. Routers connect directly within a chiplet and through die-to-die links across chiplet boundaries.

In TLM mode, the simulator divides traffic into packets with 32-byte data flits and advances simulated time until the participating components finish loading, computing, and storing. The report includes simulated latency, throughput, energy, area, and monetary cost.

### 1-1. Routing Order

The router port order is `0 Local`, `1 North`, `2 East`, `3 South`, `4 West`.
The Local port connects the router to its attached core or DRAM.

### 1-2. Routing Rules

Routers use XY routing. Packets move east or west to the destination column, then north or south to the destination row. Multicast packets share links until their routes diverge.

### 1-3. Multicast Requests

The switch arbitrates multicast requests first. A multicast head flit advances when every requested output port is unlocked and has room for a maximum-size packet. The remaining outputs arbitrate unicast requests using per-port round robin.

## 2. Execution

Run the example from the repository root.

```sh
cargo run --release -- --case=preset/model.json
```

To build the binary and run it directly, use these commands.

```sh
cargo build --release
./target/release/tlm_sim --case=preset/model.json
```

### Arguments

- `--case=<file>` loads the required case JSON. See [the example case](preset/model.json).
- `--group=<id>` runs one layer group. Omit it to run all groups in file order.
- `--mode=tlm|analytical` selects discrete-event simulation or a latency estimate. The default is `tlm`.
- `--result-dir=<directory>` saves results there. Omit it for console-only output.
- `--show-logs` enables TLM CSV logs and requires `--result-dir`. The default is `false`. Explicit `=true` and `=false` are accepted.

### Result

- `result.json` contains run and group metrics. `schema_version` identifies the JSON format.
- With `--show-logs`, TLM also writes `execution_time.csv`, `dram_access.csv`, `flowID.csv`, and `link_stats.csv`. Multi-group runs put each group's CSVs in `groups/<id>/`.
