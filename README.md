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

- `--mode=tlm` simulates flit transfers, buffering, contention, and computation as discrete events.
- `--mode=analytical` estimates latency from the maximum time required by any link, local port, or compute operation.
- `--pass-mode=internal` generates the workload from a layer group and its LP-SM placement. `external` reads the workload from `pass_info.json`. `compare` uses the external workload for timing and the internally generated workload for operation counts and compute energy accounting.

In TLM mode, `--log-dir=<path>` writes `execution_time.csv`, `dram_access.csv`,
and `flowID.csv` to the specified directory. Omit the option to run without CSV
logging.
