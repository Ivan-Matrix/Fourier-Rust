use fourier_highdim::{fit, FitConfig};

fn target(x: &[f64]) -> f64 {
    1.5
        + 2.0 * (x[0] + 2.0 * x[1]).cos()
        + 1.3 * (2.0 * x[2] - x[3]).sin()
        + 0.8 * (x[0] - x[4] + x[5]).cos()
        + 1.1 * (2.0 * x[1] + x[3] - x[5]).sin()
        + 0.5 * (x[2] + x[4]).cos()
}

fn main() {
    // Generate six-dimensional sample data.
    let n = 3000;
    let mut inputs = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);

    for i in 0..n {
        let t = i as f64;

        let x = vec![
            ((t * 0.61803398875).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.41421356237).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.73205080757).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.27182818284).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.14142135623).fract() * 2.0 - 1.0) * std::f64::consts::PI,
            ((t * 0.17320508075).fract() * 2.0 - 1.0) * std::f64::consts::PI,
        ];

        let y = target(&x);

        inputs.push(x);
        targets.push(y);
    }

    // Configure the Fourier model.
    let config = FitConfig {
        max_terms: 10,
        max_order: 3,
        max_candidates: 100_000,
        min_score: 1e-8,
    };

    // Fit the model.
    let model = fit(&inputs, &targets, &config)
        .expect("Fourier fitting failed");

    // Display results.
    println!("=== Six-dimensional Fourier Fitting ===");
    println!("Number of samples: {}", n);
    println!("Number of dimensions: 6");
    println!("Selected terms: {}", model.terms.len());
    println!("Bias: {:.6}", model.bias);

    println!("\nSelected frequencies:");

    for term in &model.terms {
        println!(
            "{:?} => cos={:.6}, sin={:.6}",
            term.frequency, term.cos_coeff, term.sin_coeff
        );
    }

    let rmse = model
        .rmse(&inputs, &targets)
        .expect("Failed to calculate RMSE");

    println!("\nTraining RMSE: {:.12}", rmse);
}
