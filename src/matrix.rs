
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    // Create a matrix from a vector
    pub fn new(
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err("Matrix dimensions must be positive".into());
        }

        let expected = rows
            .checked_mul(cols)
            .ok_or("Matrix dimensions overflow")?;

        if data.len() != expected {
            return Err(format!(
                "Expected {} elements, got {}",
                expected,
                data.len()
            ));
        }

        Ok(Self { rows, cols, data })
    }

    // Create a matrix filled with zeros
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, String> {
        let size = rows
            .checked_mul(cols)
            .ok_or("Matrix dimensions overflow")?;

        Self::new(rows, cols, vec![0.0; size])
    }

    // Get matrix dimensions
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    // Get an element
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row >= self.rows || col >= self.cols {
            return None;
        }

        Some(self.data[row * self.cols + col])
    }

    // Matrix addition
    pub fn add(&self, other: &Matrix) -> Result<Matrix, String> {
        if self.shape() != other.shape() {
            return Err("Matrix dimensions do not match".into());
        }

        let data = self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();

        Matrix::new(self.rows, self.cols, data)
    }

    // Matrix multiplication
    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, String> {
        if self.cols != other.rows {
            return Err("Invalid dimensions for matrix multiplication".into());
        }

        let mut result = Matrix::zeros(self.rows, other.cols)?;

        for i in 0..self.rows {
            for k in 0..self.cols {
                for j in 0..other.cols {
                    let a = self.data[i * self.cols + k];
                    let b = other.data[k * other.cols + j];

                    result.data[i * other.cols + j] += a * b;
                }
            }
        }

        Ok(result)
    }

    // ReLU activation function
    pub fn relu(&self) -> Matrix {
        let data = self.data
            .iter()
            .map(|&x| x.max(0.0))
            .collect();

        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
}

// Print matrix
impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.rows {
            write!(f, "[")?;

            for j in 0..self.cols {
                write!(f, "{:8.3}", self.data[i * self.cols + j])?;
            }

            writeln!(f, " ]")?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_addition() {
        let a = Matrix::new(2, 2, vec![
            1.0, 2.0,
            3.0, 4.0,
        ]).unwrap();

        let b = Matrix::new(2, 2, vec![
            5.0, 6.0,
            7.0, 8.0,
        ]).unwrap();

        let result = a.add(&b).unwrap();

        assert_eq!(
            result,
            Matrix::new(2, 2, vec![
                6.0, 8.0,
                10.0, 12.0,
            ]).unwrap()
        );
    }

    #[test]
    fn test_matrix_multiplication() {
        let a = Matrix::new(2, 2, vec![
            1.0, 2.0,
            3.0, 4.0,
        ]).unwrap();

        let b = Matrix::new(2, 2, vec![
            5.0, 6.0,
            7.0, 8.0,
        ]).unwrap();

        let result = a.matmul(&b).unwrap();

        assert_eq!(
            result,
            Matrix::new(2, 2, vec![
                19.0, 22.0,
                43.0, 50.0,
            ]).unwrap()
        );
    }

    #[test]
    fn test_relu() {
        let a = Matrix::new(2, 2, vec![
            -1.0, 2.0,
            -3.0, 4.0,
        ]).unwrap();

        let result = a.relu();

        assert_eq!(
            result,
            Matrix::new(2, 2, vec![
                0.0, 2.0,
                0.0, 4.0,
            ]).unwrap()
        );
    }
}
