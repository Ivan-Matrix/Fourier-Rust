pub fn softmax(input: &[f32]) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }

    let max_value = input.iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let exps: Vec<f32> = input
        .iter()
        .map(|&x| (x - max_value).exp())
        .collect();

    let sum: f32 = exps.iter().sum();

    exps.iter()
        .map(|&x| x / sum)
        .collect()
}
