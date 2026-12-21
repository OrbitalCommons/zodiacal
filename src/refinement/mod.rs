//! High-precision astrometric refinement.
//!
//! Takes a solved WCS and refines it to the ~10 mas absolute-astrometry level
//! by applying the full apparent-place transformation (proper motion, parallax,
//! gravitational light deflection, stellar aberration) to matched catalog stars.
//!
//! The underlying physics is implemented in `starfield`; this module adapts
//! zodiacal's catalog + observation types into starfield's `Star` / `Position`
//! pipeline and adds an unweighted iterative WCS re-fit with uncertainty diagnostics.

mod apparent;
mod refine;
mod sidecar;
mod types;

#[cfg(test)]
mod tests;

pub use apparent::apparent_radec;
pub use refine::refine_solution;
pub use sidecar::{
    DEFAULT_PIVOT_STRIDE, SidecarReader, SidecarRecord, SidecarStreamWriter, write_sidecar,
};
pub use types::{
    GaiaAstrometry, ObservationContext, ObserverState, RefinedMatch, RefinedSolution,
    RefinementCatalog, RefinementConfig, RefinementError,
};
