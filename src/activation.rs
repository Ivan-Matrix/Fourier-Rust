#[inline]
pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();

    0.5 * x * (1.0 + (c * (x + 0.044715 * x.powi(3))).tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn relu_array(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| relu(x)).collect()
}

pub fn sigmoid_array(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| sigmoid(x)).collect()
}

pub fn tanh_array(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| tanh(x)).collect()
}

pub fn gelu_array(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| gelu(x)).collect()
}

pub fn silu_array(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| silu(x)).collect()
}
