
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn main() {
    let data = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 0.0),
    ];

    let mut w = [[0.2, -0.3], [0.4, 0.1]];
    let mut b = [0.1, -0.2];
    let mut v = [0.3, -0.4];
    let mut bo = 0.2;

    let learning_rate = 1.0;

    for epoch in 0..30_000 {
        for (x, target) in data {
            let h = [
                sigmoid(x[0] * w[0][0] + x[1] * w[1][0] + b[0]),
                sigmoid(x[0] * w[0][1] + x[1] * w[1][1] + b[1]),
            ];

            let output = sigmoid(h[0] * v[0] + h[1] * v[1] + bo);

            let delta_out =
                (output - target) * output * (1.0 - output);

            let delta_hidden = [
                delta_out * v[0] * h[0] * (1.0 - h[0]),
                delta_out * v[1] * h[1] * (1.0 - h[1]),
            ];

            for j in 0..2 {
                v[j] -= learning_rate * delta_out * h[j];
                b[j] -= learning_rate * delta_hidden[j];
            }

            bo -= learning_rate * delta_out;

            for i in 0..2 {
                for j in 0..2 {
                    w[i][j] -= learning_rate * delta_hidden[j] * x[i];
                }
            }
        }

        if epoch % 5000 == 0 {
            println!("Epoch: {}", epoch);
        }
    }

    println!("\nAI predictions:");

    for (x, target) in data {
        let h = [
            sigmoid(x[0] * w[0][0] + x[1] * w[1][0] + b[0]),
            sigmoid(x[0] * w[0][1] + x[1] * w[1][1] + b[1]),
        ];

        let output = sigmoid(h[0] * v[0] + h[1] * v[1] + bo);

        println!(
            "{} XOR {} = {:.4} (expected {})",
            x[0] as i32,
            x[1] as i32,
            output,
            target as i32
        );
    }
}
