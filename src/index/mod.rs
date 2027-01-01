// `index::index` trips clippy::module_inception. Allowed rather than renamed:
// the path is public and imported by tests/benches; revisit when the public
// surface is locked down.
#[allow(clippy::module_inception)]
pub mod index;
pub(crate) mod crew;
pub(crate) mod desk;
pub(crate) mod one_bit;
pub(crate) mod quant;
pub mod search;
pub(crate) mod sketch;
