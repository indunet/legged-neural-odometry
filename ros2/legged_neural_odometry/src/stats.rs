/// NumPy's default linear quantile (finite, nonempty inputs).
pub(crate) fn quantile(mut values: Vec<f64>, p: f64) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let index = (values.len() - 1) as f64 * p;
    let lower = index.floor() as usize;
    let upper = index.ceil() as usize;
    values[lower] + (index - lower as f64) * (values[upper] - values[lower])
}
