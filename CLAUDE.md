# CLAUDE.md

## Building and serving
- Build WASM for the web frontend with `wasm-pack build --target web --out-dir www/pkg --no-typescript`. Any Rust change under `src/` will not take effect in the browser until `www/pkg` is rebuilt.
- Serve with `python serve.py [port]`; `serve.py` sends `Cache-Control: no-store`, persists live calibration to `calibration.json`, writes calibration sessions under `recordings/`, and relays OpenBCI WiFi Shield TCP packets (`SHIELD_TCP_PORT`, default `3000`).

## Testing and EMG decoder evaluation
- Unit tests: `cargo test --release` (synthetic `User` tests in `src/emg/gesture.rs` exercise envelope/template paths without `push_filtered`, so `lda` stays `None` unless filtered samples are also fed into `CovTracker`).
- Real Cyton benchmarks in `src/emg/replay_tests.rs` are `#[ignore]`: run `cargo test --release replay_recordings -- --ignored --nocapture` and `cargo test --release cross_hold_and_live_cal_check -- --ignored --nocapture`.
- Always check cross-hold (`Hold 1 -> Hold 2`) and faint-effort accuracy in `cross_hold_and_live_cal_check`, not just within-hold splits: surface EMG channel resting noise varies ~5x across electrodes and CAR couples active channels into quiet ones at high effort, so a single-centroid classifier trained only on hard/medium holds misclassifies light contractions and ramp-ups/releases toward whichever movement had the quietest calibration hold.
- `Calibration<G>` omits derived runtime tables (`stasis_by`, `coupling`, `top`, `lda`); `GestureControl::restore()` must recompute all of them (`relearn`, `update_stasis`, `update_coupling`, `update_top`) so page reloads match freshly finished calibrations.
