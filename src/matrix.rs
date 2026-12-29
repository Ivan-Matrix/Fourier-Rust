pub fn matrix_add(
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x + y)
        .collect()
}

pub fn matrix_sub(
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x - y)
        .collect()
}

pub fn matrix_mul_elementwise(
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x * y)
        .collect()
}

pub fn transpose(
    input: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(input.len(), rows * cols);

    let mut output = vec![0.0; input.len()];

    for i in 0..rows {
        for j in 0..cols {
            output[j * rows + i] = input[i * cols + j];
        }
    }

    output
}

pub fn matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);

    let mut c = vec![0.0; m * n];

    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];

            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }

    c
}

pub fn matvec(
    a: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(a.len(), rows * cols);
    assert_eq!(x.len(), cols);

    let mut output = vec![0.0; rows];

    for i in 0..rows {
        let mut sum = 0.0;

        for j in 0..cols {
            sum += a[i * cols + j] * x[j];
        }

        output[i] = sum;
    }

    output
}

pub fn sum(input: &[f32]) -> f32 {
    input.iter().sum()
}

pub fn mean(input: &[f32]) -> f32 {
    assert!(!input.is_empty());

    sum(input) / input.len() as f32
}

pub fn max(input: &[f32]) -> f32 {
    input.iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

pub fn min(input: &[f32]) -> f32 {
    input.iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x * y)
        .sum()
}

pub fn l2_norm(input: &[f32]) -> f32 {
    input.iter()
        .map(|&x| x * x)
        .sum::<f32>()
        .sqrt()
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
