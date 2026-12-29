下面给你一套完整的 Rust 高维傅里叶拟合库，采用我们刚才确定的方案：

D + B：不规则采样 + 稀疏频率自动筛选 + 最小二乘拟合。

这套实现不依赖 FFT，可以处理任意维度、非规则分布的采样点，并且能够自动寻找重要的傅里叶频率。

我们把它设计成一个可以独立使用、后续方便扩展的 Rust 项目，而不只是一个简单的演示函数。

一、整体算法架构

输入采样数据

频率候选生成

总阶数约束 / 稀疏频率搜索

傅里叶设计矩阵

稀疏频率筛选

OMP（正交匹配追踪）

最小二乘重新拟合

QR / SVD

输出拟合模型

频率、系数、预测、误差

这里选择 OMP 而不是一开始就使用 LASSO，主要是因为 OMP 更容易实现一个完整的、无复杂优化器依赖的 Rust 版本。后续可以增加 LASSO 作为另一种求解器。

二、数学模型

对于 维输入：

\mathbf{x}=(x_1,\ldots,x_d)

定义频率向量：

\mathbf{k}=(k_1,\ldots,k_d)

傅里叶展开：

f(\mathbf{x})=
a_0+
\sum_{\mathbf{k}\in\Lambda}
\left\[
a_{\\mathbf{k}}\\cos(\\mathbf{k}\\cdot\\mathbf{x})
+b_{\\mathbf{k}}\\sin(\\mathbf{k}\\cdot\\mathbf{x})
\\right\]

这里使用实数表示，避免复数系数约束带来的额外复杂性。

对于每个频率，只保留一组正负等价的频率表示，避免重复基函数。

拟合目标：

\min_{\mathbf{a},\mathbf{b}}
\sum_{i=1}^{M}
\left(y_i-\hat f(\mathbf{x}_i)\right)^2

OMP 负责筛选重要频率，最小二乘负责重新估计所有入选系数。

三、完整 Rust 项目

这里采用 nalgebra 而不是直接绑定 BLAS/LAPACK，原因是它更容易跨平台编译，也适合先构建通用算法库。

项目结构：

highdim-fourier/
├── Cargo.toml
├── src/
│   └── lib.rs
└── examples/
    └── demo.rs

1. Cargo.toml

[package]
name = "highdim-fourier"
version = "0.1.0"
edition = "2021"
[dependencies]
nalgebra = "0.33"
rayon = "1.10"

2. src/lib.rs

这是核心实现，包含：

* 多维频率候选生成；
* 傅里叶基函数计算；
* OMP 稀疏频率选择；
* SVD 最小二乘；
* 模型预测；
* 批量并行预测；
* 拟合误差计算。

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
#[derive(Clone, Debug)]
pub struct FitConfig {
    /// 最大总频率阶数，即 sum(|k_i|)
    pub max_order: usize,
    /// 最多选择多少组频率
    pub max_terms: usize,
    /// 相对残差停止阈值
    pub tolerance: f64,
    /// 最大候选频率数量，防止内存和计算量爆炸
    pub max_candidates: usize,
    /// SVD 数值容差
    pub svd_tolerance: f64,
}
impl Default for FitConfig {
    fn default() -> Self {
        Self {
            max_order: 3,
            max_terms: 20,
            tolerance: 1e-8,
            max_candidates: 100_000,
            svd_tolerance: 1e-10,
        }
    }
}
#[derive(Debug)]
pub enum FourierError {
    EmptyData,
    DimensionMismatch,
    InvalidValue,
    InvalidConfig,
    TooManyCandidates,
    SolverFailure,
}
#[derive(Clone, Debug)]
pub struct FourierModel {
    dimensions: usize,
    /// 选中的频率向量
    frequencies: Vec<Vec<i32>>,
    /// 常数项
    intercept: f64,
    /// cos 系数
    cos_coeffs: Vec<f64>,
    /// sin 系数
    sin_coeffs: Vec<f64>,
}
impl FourierModel {
    /// 拟合高维傅里叶级数
    ///
    /// samples: M 个 d 维采样点
    /// targets: M 个函数值
    ///
    /// 输入坐标必须使用弧度，
    /// 每个维度对应周期 2π。
    pub fn fit(
        samples: &[Vec<f64>],
        targets: &[f64],
        config: FitConfig,
    ) -> Result<Self, FourierError> {
        if samples.is_empty() || targets.is_empty() {
            return Err(FourierError::EmptyData);
        }
        if samples.len() != targets.len() {
            return Err(FourierError::DimensionMismatch);
        }
        let dimensions = samples[0].len();
        if dimensions == 0 {
            return Err(FourierError::DimensionMismatch);
        }
        if samples.iter().any(|x| {
            x.len() != dimensions ||
            x.iter().any(|v| !v.is_finite())
        }) || targets.iter().any(|v| !v.is_finite()) {
            return Err(FourierError::InvalidValue);
        }
        if config.max_terms == 0
            || config.max_candidates == 0
            || config.max_order == 0
            || !config.tolerance.is_finite()
            || config.tolerance < 0.0
            || !config.svd_tolerance.is_finite()
            || config.svd_tolerance <= 0.0
        {
            return Err(FourierError::InvalidConfig);
        }
        let m = samples.len();
        let y = DVector::from_column_slice(targets);
        // 生成稀疏候选频率
        let frequencies = generate_frequencies(
            dimensions,
            config.max_order,
            config.max_candidates,
        )?;
        if frequencies.is_empty() {
            return Err(FourierError::InvalidConfig);
        }
        // 初始模型：只有常数项
        let mut selected: Vec<usize> = Vec::new();
        let mut coefficients = DVector::from_element(
            1,
            y.iter().sum::<f64>() / m as f64,
        );
        let initial_residual = &y
            - DVector::from_element(
                m,
                coefficients[0],
            );
        let initial_norm = initial_residual.norm();
        if initial_norm <= 1e-14 {
            return Ok(Self {
                dimensions,
                frequencies: Vec::new(),
                intercept: coefficients[0],
                cos_coeffs: Vec::new(),
                sin_coeffs: Vec::new(),
            });
        }
        let mut residual = initial_residual;
        // OMP：按频率组选择 cos + sin
        for _ in 0..config.max_terms {
            let mut best_index = None;
            let mut best_score = 0.0_f64;
            for (idx, freq) in frequencies.iter().enumerate() {
                if selected.contains(&idx) {
                    continue;
                }
                let mut cos_dot = 0.0;
                let mut sin_dot = 0.0;
                let mut cos_norm = 0.0;
                let mut sin_norm = 0.0;
                for i in 0..m {
                    let phase = dot_phase(
                        &samples[i],
                        freq,
                    );
                    let c = phase.cos();
                    let s = phase.sin();
                    cos_dot += c * residual[i];
                    sin_dot += s * residual[i];
                    cos_norm += c * c;
                    sin_norm += s * s;
                }
                if cos_norm <= 1e-20
                    || sin_norm <= 1e-20 {
                    continue;
                }
                // 组相关性评分
                let score = (
                    (cos_dot / cos_norm.sqrt()).powi(2)
                    +
                    (sin_dot / sin_norm.sqrt()).powi(2)
                ).sqrt();
                if score > best_score {
                    best_score = score;
                    best_index = Some(idx);
                }
            }
            let idx = match best_index {
                Some(v) => v,
                None => break,
            };
            selected.push(idx);
            // 构建设计矩阵
            let columns = 1 + 2 * selected.len();
            let a = DMatrix::from_fn(
                m,
                columns,
                |i, j| {
                    if j == 0 {
                        return 1.0;
                    }
                    let group = (j - 1) / 2;
                    let freq = &frequencies[
                        selected[group]
                    ];
                    let phase = dot_phase(
                        &samples[i],
                        freq,
                    );
                    if (j - 1) % 2 == 0 {
                        phase.cos()
                    } else {
                        phase.sin()
                    }
                },
            );
            // SVD 最小二乘求解
            let svd = a.clone().svd(true, true);
            coefficients = svd
                .solve(&y, config.svd_tolerance)
                .map_err(|_| FourierError::SolverFailure)?;
            residual = &y - &a * &coefficients;
            let relative_error =
                residual.norm() / initial_norm;
            if relative_error <= config.tolerance {
                break;
            }
        }
        let mut cos_coeffs = Vec::new();
        let mut sin_coeffs = Vec::new();
        for i in 0..selected.len() {
            cos_coeffs.push(
                coefficients[1 + 2 * i]
            );
            sin_coeffs.push(
                coefficients[2 + 2 * i]
            );
        }
        let selected_frequencies = selected
            .iter()
            .map(|&i| frequencies[i].clone())
            .collect();
        Ok(Self {
            dimensions,
            frequencies: selected_frequencies,
            intercept: coefficients[0],
            cos_coeffs,
            sin_coeffs,
        })
    }
    /// 单点预测
    pub fn predict(&self, x: &[f64]) -> f64 {
        assert_eq!(
            x.len(),
            self.dimensions,
            "Input dimension mismatch"
        );
        let mut result = self.intercept;
        for i in 0..self.frequencies.len() {
            let phase = dot_phase(
                x,
                &self.frequencies[i],
            );
            result += self.cos_coeffs[i] * phase.cos();
            result += self.sin_coeffs[i] * phase.sin();
        }
        result
    }
    /// 多点并行预测
    pub fn predict_batch(
        &self,
        samples: &[Vec<f64>],
    ) -> Vec<f64> {
        samples.par_iter()
            .map(|x| self.predict(x))
            .collect()
    }
    /// 返回频率集合
    pub fn frequencies(&self) -> &[Vec<i32>] {
        &self.frequencies
    }
    /// 返回常数项
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
    /// 返回余弦系数
    pub fn cos_coeffs(&self) -> &[f64] {
        &self.cos_coeffs
    }
    /// 返回正弦系数
    pub fn sin_coeffs(&self) -> &[f64] {
        &self.sin_coeffs
    }
    /// 返回输入维度
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
    /// 计算 RMSE
    pub fn rmse(
        &self,
        samples: &[Vec<f64>],
        targets: &[f64],
    ) -> f64 {
        assert_eq!(samples.len(), targets.len());
        let mse = samples.iter()
            .zip(targets.iter())
            .map(|(x, y)| {
                let error = self.predict(x) - y;
                error * error
            })
            .sum::<f64>()
            / samples.len() as f64;
        mse.sqrt()
    }
}
/// 计算 k · x
fn dot_phase(
    x: &[f64],
    k: &[i32],
) -> f64 {
    x.iter()
        .zip(k.iter())
        .map(|(&xi, &ki)| xi * ki as f64)
        .sum()
}
/// 生成总阶数不超过 max_order 的频率向量
///
/// 使用正负频率等价的对称性，
/// 只保留第一个非零元素为正的频率。
fn generate_frequencies(
    dimensions: usize,
    max_order: usize,
    max_candidates: usize,
) -> Result<Vec<Vec<i32>>, FourierError> {
    fn recurse(
        pos: usize,
        dimensions: usize,
        remaining: usize,
        current: &mut Vec<i32>,
        output: &mut Vec<Vec<i32>>,
        max_candidates: usize,
    ) -> Result<(), FourierError> {
        if pos == dimensions {
            if current.iter().all(|&v| v == 0) {
                return Ok(());
            }
            let first = current.iter()
                .find(|&&v| v != 0)
                .copied()
                .unwrap_or(0);
            if first > 0 {
                if output.len() >= max_candidates {
                    return Err(
                        FourierError::TooManyCandidates
                    );
                }
                output.push(current.clone());
            }
            return Ok(());
        }
        let r = remaining as i32;
        for value in -r..=r {
            let cost = value.unsigned_abs() as usize;
            if cost > remaining {
                continue;
            }
            current.push(value);
            recurse(
                pos + 1,
                dimensions,
                remaining - cost,
                current,
                output,
                max_candidates,
            )?;
            current.pop();
        }
        Ok(())
    }
    let mut output = Vec::new();
    recurse(
        0,
        dimensions,
        max_order,
        &mut Vec::with_capacity(dimensions),
        &mut output,
        max_candidates,
    )?;
    Ok(output)
}

3. examples/demo.rs

下面构造一个二维非规则采样问题，验证整个拟合过程。

我们假设真实函数是：

f(x_1,x_2)=
1.2+
2\cos(x_1+2x_2)
+0.7\sin(2x_1-x_2)

算法并不知道真实频率，需要自己找出来。

use highdim_fourier::{FitConfig, FourierModel};
use std::f64::consts::PI;
fn target(x: &[f64]) -> f64 {
    1.2
        + 2.0 * (x[0] + 2.0 * x[1]).cos()
        + 0.7 * (2.0 * x[0] - x[1]).sin()
}
fn main() {
    let mut samples = Vec::new();
    let mut targets = Vec::new();
    // 构造非规则采样数据
    for i in 0..500 {
        let x1 = ((i * 37 % 997) as f64 / 997.0)
            * 2.0 * PI;
        let x2 = ((i * 71 % 991) as f64 / 991.0)
            * 2.0 * PI;
        let x = vec![x1, x2];
        let y = target(&x);
        samples.push(x);
        targets.push(y);
    }
    // 配置拟合参数
    let config = FitConfig {
        max_order: 3,
        max_terms: 5,
        tolerance: 1e-10,
        max_candidates: 10000,
        svd_tolerance: 1e-12,
    };
    // 拟合
    let model = FourierModel::fit(
        &samples,
        &targets,
        config,
    ).expect("Fit failed");
    // 输出模型
    println!("Dimensions: {}", model.dimensions());
    println!("Intercept: {}", model.intercept());
    println!("Selected frequencies:");
    for (i, freq) in model.frequencies().iter().enumerate() {
        println!(
            "{:?} => cos: {:.8}, sin: {:.8}",
            freq,
            model.cos_coeffs()[i],
            model.sin_coeffs()[i],
        );
    }
    // 计算训练误差
    let rmse = model.rmse(
        &samples,
        &targets,
    );
    println!("Training RMSE: {:.12}", rmse);
    // 测试一个新点
    let x = vec![1.0, 2.0];
    let prediction = model.predict(&x);
    let actual = target(&x);
    println!("Prediction: {}", prediction);
    println!("Actual: {}", actual);
    println!("Error: {}", (prediction - actual).abs());
}

运行：

cargo run --release --example demo

预期结果是找到两个主要频率：

* [1, 2]
* [2, -1]

对应系数接近：

频率	cos 系数	sin 系数
(1, 2)	2.0	0
(2, -1)	0	0.7

注意：OMP 的选择顺序不固定为上述顺序，具体取决于采样数据和相关性评分。

四、如何扩展到真正的高维空间？

这里有一个非常关键的问题。

假设维度是 50，最大总频率阶数是 3。

我们没有必要枚举：

(2N+1)^{50}

而是采用总阶数约束：

\boxed{
\Lambda=
\left\{
\mathbf{k}\in\mathbb Z^{50}:
\sum_{j=1}^{50}|k_j|\leq 3
\right\}
}

这种频率集合比完整张量积小得多。

但是，即使如此，候选频率数量仍然会随维度增长。对于非常高维的情况，需要进一步使用随机频率搜索、分块搜索或者分层筛选。

推荐的后续优化

优化方向	作用
Rayon 并行频率搜索	加速 OMP 相关性计算
随机频率采样	避免枚举巨大候选集合
增量 QR 分解	减少重复 SVD 计算
LASSO	提高稀疏频率筛选能力
GPU	加速大规模设计矩阵计算
自适应频率搜索	自动提高重要频率附近的搜索精度

五、真实物理变量如何转换？

实际应用中，输入通常不是弧度，而是：

x_j\inL_j,U_j

例如：

* 温度：20～100；
* 压力：0～500；
* 时间：0～24；
* 空间坐标：-10～10。

需要将每个维度映射到周期区间：

\boxed{
\theta_j=
2\pi\frac{x_j-L_j}{U_j-L_j}
}

然后把 输入拟合器。

注意：这种映射意味着模型假设区间两端具有周期连接关系。如果实际函数在边界不连续，可能产生 Gibbs 现象。这时需要考虑边界延拓、窗口函数或其他非周期基函数。

六、性能和算法上的几个注意事项

目前这份代码是一个完整的基础版本，但如果要用于几十维、几百维的大规模数据，还需要注意：

* 候选频率数量：即使采用总阶数约束，候选数量仍然可能很大。
* 重复 SVD：当前每选出一个频率组，就重新计算一次 SVD。大数据下可以换成增量 QR。
* 内存：当前只存储选中频率的设计矩阵，避免完整存储所有候选矩阵。
* 过拟合：需要将训练集与验证集分开，不能只看训练 RMSE。
* 频率搜索：当前 OMP 只能从给定的候选频率集合中寻找频率，不会自动发现候选集合之外的频率。

七、我建议最终把它发展成什么样？

如果准备长期使用，我建议把它升级为一个通用的 Rust 数值拟合库：

HighDim Fourier

建议的后续架构

Data Layer

任意采样数据

Basis Layer

Fourier / Cosine / Sine

Frequency Search

OMP / LASSO

Solver Layer

QR / SVD

Backend

CPU / Rayon / GPU

Model API

Fit / Predict / Serialize

还有一个我特别想强调的技术方向：

如果你的最终目标是 50～500 维甚至更高维的函数拟合，我不建议一直沿用普通 OMP。

更值得研究的是：

* Sparse Fourier Transform
* Adaptive Fourier Sampling
* Hyperbolic Cross Approximation
* ANOVA Fourier Decomposition
* Tensor Train Fourier Approximation

这些方法可以进一步缓解维度灾难。

目前给你的代码适合作为基础版本 V1，已经具备完整的拟合和预测流程，但还不是针对数百维数据优化的最终版本。