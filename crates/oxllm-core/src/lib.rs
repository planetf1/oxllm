pub mod config;
pub mod decision;
pub mod error;
pub mod metadata;
pub mod router;
pub mod state;
pub mod telemetry;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
