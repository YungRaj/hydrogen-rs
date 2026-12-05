//! Small-data ridge ranker for surrogate active learning.

/// Evaluate a linear ridge regression surrogate `bias + dot(weights, features)`.
pub fn ridge_predict_linear(weights: &[f64], bias: f64, features: &[f64]) -> f64 {
    let dot: f64 = weights.iter().zip(features).map(|(&w, &x)| w * x).sum();
    bias + dot
}
