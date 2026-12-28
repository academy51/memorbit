//! The search index of the stores in Python that have none of their own. See
//! core/src/stores/packed.rs.

use ::memorbit::stores::packed;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;

use crate::custom::{from_record, to_results};
use crate::to_py_err;

#[pyfunction]
pub fn pack_entry(record: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    Ok(packed::pack_entry(&from_record(record)?))
}

#[pyfunction]
pub fn shortlist_size(limit: usize, embedding: Option<Vec<f32>>) -> Option<usize> {
    packed::shortlist_size(limit, embedding.as_deref())
}

#[pyfunction]
pub fn shortlist(
    py: Python<'_>,
    entries: Vec<PyBackedBytes>,
    user_id: &str,
    query: &str,
    embedding: Option<Vec<f32>>,
    size: usize,
) -> PyResult<Vec<(usize, f64)>> {
    let entries: Vec<&[u8]> = entries.iter().map(|entry| &entry[..]).collect();
    py.detach(|| packed::shortlist(&entries, user_id, query, embedding.as_deref(), size))
        .map_err(to_py_err)
}

#[pyfunction]
pub fn rank_shortlist<'py>(
    py: Python<'py>,
    found: Vec<(Bound<'py, PyAny>, f64)>,
    embedding: Option<Vec<f32>>,
    limit: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let found: PyResult<Vec<_>> =
        found.iter().map(|(record, keyword)| Ok((from_record(record)?, *keyword))).collect();
    to_results(py, packed::rank_shortlist(found?, embedding.as_deref(), limit))
}
