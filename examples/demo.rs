use fourier_highdim::{fit, FitConfig};

fn target(x: &[f64]) -> f64 {
    1.2
        + 2.0 * (x[0] + 2.0 * x[1]).cos()
        + 0.7 * (2.0 * x[2] - x[3]).sin()
}

fn main() {
    let n = 1000;
    let mut inputs = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);

    // 确定性生成训练样本，范围为 [-PI, PI]
    for i in 0..n {
        let t = i as f64;

        let x = vec![
            ((t * 0.61803398875).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.41421356237).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.73205080757).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.27182818284).fract() * 2.0 - 1.0) * std::f64::consts::PI,
        ];

        let y = target(&x);

        inputs.push(x);
        targets.push(y);
    }

    let config = FitConfig {
        max_terms: 8,
        max_order: 3,
        max_candidates: 100_000,
        min_score: 1e-8,
    };

    let model = fit(&inputs, &targets, &config).unwrap();

    println!("Bias: {:.6}", model.bias);
    println!("Selected frequencies:");

    for term in &model.terms {
        println!(
            "{:?} => cos={:.6}, sin={:.6}",
            term.frequency,
            term.cos_coeff,
            term.sin_coeff
        );
    }

    println!(
        "RMSE: {:.10}",
        model.rmse(&inputs, &targets).unwrap()
    );
}
