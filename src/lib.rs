use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct FitConfig {
    /// 最多选择多少个频率
    pub max_terms: usize,

    /// 频率向量的 L1 范数上限
    pub max_order: usize,

    /// 最多生成多少个候选频率
    pub max_candidates: usize,

    /// 低于该分数时停止搜索
    pub min_score: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            max_terms: 32,
            max_order: 2,
            max_candidates: 100_000,
            min_score: 1e-8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FourierTerm {
    pub frequency: Vec<i32>,
    pub cos_coeff: f64,
    pub sin_coeff: f64,
}

#[derive(Clone, Debug)]
pub struct FourierModel {
    pub dimensions: usize,
    pub bias: f64,
    pub terms: Vec<FourierTerm>,
}

impl FourierModel {
    pub fn predict(&self, x: &[f64]) -> Result<f64, String> {
        if x.len() != self.dimensions {
            return Err("Input dimension mismatch".into());
        }

        let mut result = self.bias;

        for term in &self.terms {
            let phase: f64 = x
                .iter()
                .zip(term.frequency.iter())
                .map(|(v, w)| v * (*w as f64))
                .sum();

            result += term.cos_coeff * phase.cos()
                + term.sin_coeff * phase.sin();
        }

        Ok(result)
    }

    pub fn predict_batch(
        &self,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<f64>, String> {
        inputs.iter().map(|x| self.predict(x)).collect()
    }

    pub fn rmse(
        &self,
        inputs: &[Vec<f64>],
        targets: &[f64],
    ) -> Result<f64, String> {
        if inputs.len() != targets.len() || inputs.is_empty() {
            return Err("Invalid evaluation data".into());
        }

        let mut sum = 0.0;

        for (x, y) in inputs.iter().zip(targets) {
            let error = self.predict(x)? - y;
            sum += error * error;
        }

        Ok((sum / inputs.len() as f64).sqrt())
    }
}

fn phase(x: &[f64], frequency: &[i32]) -> f64 {
    x.iter()
        .zip(frequency.iter())
        .map(|(v, w)| v * (*w as f64))
        .sum()
}

/// 生成 L1 范数不超过 max_order 的整数频率。
/// 利用 ±w 对应同一个 cos/sin 频率组的性质，
/// 只保留第一个非零元素为正的频率。
fn generate_frequencies(
    dimensions: usize,
    max_order: usize,
    max_candidates: usize,
) -> Vec<Vec<i32>> {
    fn recurse(
        dim: usize,
        remaining: usize,
        used: usize,
        current: &mut [i32],
        output: &mut Vec<Vec<i32>>,
        limit: usize,
    ) {
        if output.len() >= limit {
            return;
        }

        if dim == current.len() {
            if used == 0 {
                return;
            }

            // 去掉频率向量的正负重复
            let first = current.iter().find(|&&v| v != 0);

            if matches!(first, Some(&v) if v > 0) {
                output.push(current.to_vec());
            }

            return;
        }

        let bound = remaining as i32;

        for value in -bound..=bound {
            current[dim] = value;

            recurse(
                dim + 1,
                remaining - value.unsigned_abs() as usize,
                used + value.unsigned_abs() as usize,
                current,
                output,
                limit,
            );

            if output.len() >= limit {
                return;
            }
        }

        current[dim] = 0;
    }

    let mut output = Vec::new();
    let mut current = vec![0; dimensions];

    recurse(
        0,
        max_order,
        0,
        &mut current,
        &mut output,
        max_candidates,
    );

    output
}

/// 构建设计矩阵：
/// [1, cos(w1*x), sin(w1*x), cos(w2*x), sin(w2*x), ...]
fn build_matrix(
    inputs: &[Vec<f64>],
    frequencies: &[Vec<i32>],
) -> DMatrix<f64> {
    let n = inputs.len();
    let p = 1 + 2 * frequencies.len();

    DMatrix::from_fn(n, p, |i, j| {
        if j == 0 {
            return 1.0;
        }

        let term = (j - 1) / 2;
        let angle = phase(&inputs[i], &frequencies[term]);

        if j % 2 == 1 {
            angle.cos()
        } else {
            angle.sin()
        }
    })
}

/// 给定频率，使用 SVD 求解线性最小二乘。
fn solve_coefficients(
    inputs: &[Vec<f64>],
    targets: &DVector<f64>,
    frequencies: &[Vec<i32>],
) -> Result<(DVector<f64>, DVector<f64>), String> {
    let matrix = build_matrix(inputs, frequencies);

    let svd = matrix.clone().svd(true, true);

    let coefficients = svd
        .solve(targets, 1e-10)
        .map_err(|_| "SVD least-squares failed".to_string())?;

    let residual = targets - &matrix * &coefficients;

    Ok((coefficients, residual))
}

/// 评估一个候选频率对当前残差的解释能力。
///
/// 这里分别归一化 cos 和 sin 列，
/// 使用两者相关性的平方和作为快速贪心评分。
fn candidate_score(
    inputs: &[Vec<f64>],
    residual: &DVector<f64>,
    frequency: &[i32],
) -> f64 {
    let n = inputs.len() as f64;

    let mut mean_cos = 0.0;
    let mut mean_sin = 0.0;

    for x in inputs {
        let angle = phase(x, frequency);
        mean_cos += angle.cos();
        mean_sin += angle.sin();
    }

    mean_cos /= n;
    mean_sin /= n;

    let mut norm_cos = 0.0;
    let mut norm_sin = 0.0;
    let mut dot_cos = 0.0;
    let mut dot_sin = 0.0;

    for (i, x) in inputs.iter().enumerate() {
        let angle = phase(x, frequency);

        let c = angle.cos() - mean_cos;
        let s = angle.sin() - mean_sin;

        norm_cos += c * c;
        norm_sin += s * s;

        dot_cos += c * residual[i];
        dot_sin += s * residual[i];
    }

    let score_cos = if norm_cos > 1e-14 {
        dot_cos * dot_cos / norm_cos
    } else {
        0.0
    };

    let score_sin = if norm_sin > 1e-14 {
        dot_sin * dot_sin / norm_sin
    } else {
        0.0
    };

    (score_cos + score_sin).sqrt()
}

/// 稀疏多维傅里叶拟合
pub fn fit(
    inputs: &[Vec<f64>],
    targets: &[f64],
    config: &FitConfig,
) -> Result<FourierModel, String> {
    if inputs.is_empty() || inputs.len() != targets.len() {
        return Err("Invalid training data".into());
    }

    let dimensions = inputs[0].len();

    if dimensions == 0
        || inputs.iter().any(|x| {
            x.len() != dimensions || x.iter().any(|v| !v.is_finite())
        })
        || targets.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid input values or dimensions".into());
    }

    if config.max_order == 0 || config.max_terms == 0 {
        return Err("max_order and max_terms must be positive".into());
    }

    let candidates = generate_frequencies(
        dimensions,
        config.max_order,
        config.max_candidates,
    );

    if candidates.is_empty() {
        return Err("No candidate frequencies generated".into());
    }

    let y = DVector::from_column_slice(targets);

    let mut selected: Vec<Vec<i32>> = Vec::new();
    let mut selected_indices = vec![false; candidates.len()];

    let mut coefficients = DVector::zeros(1);
    let mut residual = y.clone();

    for _ in 0..config.max_terms.min(candidates.len()) {
        // 当前模型残差
        let mut best_index = None;
        let mut best_score = 0.0;

        // 并行扫描候选频率
        let best = candidates
            .par_iter()
            .enumerate()
            .filter(|(i, _)| !selected_indices[*i])
            .map(|(i, frequency)| {
                let score = candidate_score(
                    inputs,
                    &residual,
                    frequency,
                );

                (i, score)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));

        if let Some((index, score)) = best {
            best_index = Some(index);
            best_score = score;
        }

        if best_score <= config.min_score {
            break;
        }

        let index = best_index.unwrap();

        selected_indices[index] = true;
        selected.push(candidates[index].clone());

        // 对所有已选频率重新做最小二乘拟合
        let (new_coefficients, new_residual) =
            solve_coefficients(inputs, &y, &selected)?;

        coefficients = new_coefficients;
        residual = new_residual;
    }

    if selected.is_empty() {
        return Ok(FourierModel {
            dimensions,
            bias: targets.iter().sum::<f64>() / targets.len() as f64,
            terms: Vec::new(),
        });
    }

    let mut terms = Vec::with_capacity(selected.len());

    for (i, frequency) in selected.into_iter().enumerate() {
        terms.push(FourierTerm {
            frequency,
            cos_coeff: coefficients[1 + 2 * i],
            sin_coeff: coefficients[2 + 2 * i],
        });
    }

    Ok(FourierModel {
        dimensions,
        bias: coefficients[0],
        terms,
    })
}
