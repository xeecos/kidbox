# PSoXide emulator core (vendored subset)

- Upstream: https://github.com/EBonura/PSoXide-emulator (commit `8545b2f`, 2026-12-15)
- License: GPL-2.0-or-later (see `LICENSE`)
- Crates kept: `emulator-core`, `psx-hw`, `psx-iso`, `psx-trace`, `psx-gte-core`, `psx-math`,
  `psx-telemetry`, `psoxide-settings`, `psoxide-jit`.
- Changes from upstream:
  - Root workspace reduced to the crates above; dev-dependencies/examples/tests removed so the
    subset builds with stable Rust 1.87+ without the pinned nightly/SDK.
  - GPU output uses `emulator-core`'s built-in software rasterizer + `Gpu::display_rgba8()`;
    no wgpu frontend crates are vendored.
- The KidBox frontend (eframe/egui/glow GLES2, inputs, PipeWire audio, memcard persistence) lives
  in `examples/ps1`.
