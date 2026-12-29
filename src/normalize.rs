pub fn layer_norm(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> Vec<f32> {
    assert_eq!(input.len(), gamma.len());
    assert_eq!(input.len(), beta.len());

    if input.is_empty() {
        return Vec::new();
    }

    let n = input.len() as f32;

    let mean = input.iter().sum::<f32>() / n;

    let variance = input
        .iter()
        .map(|&x| (x - mean).powi(2))
        .sum::<f32>() / n;

    let inv_std = 1.0 / (variance + eps).sqrt();

    input.iter()
        .zip(gamma.iter())
        .zip(beta.iter())
        .map(|((&x, &g), &b)| {
            (x - mean) * inv_std * g + b
        })
        .collect()
}
