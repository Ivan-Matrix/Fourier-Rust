pub mod matrix;

use std::fs;
use std::io;

fn read_u32(data: &[u8], offset: usize) -> io::Result<u32> {
    let bytes = data.get(offset..offset + 4)
        .ok_or_else(|| io::Error::new(
            io::ErrorKind::InvalidData,
            "Unexpected end of IDX file"
        ))?;

    Ok(u32::from_be_bytes(bytes.try_into().unwrap()))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    // 读取图片和标签
    let images = fs::read("data/train-images-idx3-ubyte")?;
    let labels = fs::read("data/train-labels-idx1-ubyte")?;

    // 检查 IDX 文件头
    let image_magic = read_u32(&images, 0)?;
    let label_magic = read_u32(&labels, 0)?;

    if image_magic != 2051 || label_magic != 2049 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid MNIST IDX format"
        ).into());
    }

    let image_count = read_u32(&images, 4)? as usize;
    let label_count = read_u32(&labels, 4)? as usize;

    let rows = read_u32(&images, 8)? as usize;
    let cols = read_u32(&images, 12)? as usize;

    println!("MNIST Dataset Loaded!");
    println!("Images: {}", image_count);
    println!("Labels: {}", label_count);
    println!("Image size: {} x {}", rows, cols);

    if image_count == 0 || label_count == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Empty MNIST dataset"
        ).into());
    }

    if rows != 28 || cols != 28 || image_count != label_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unexpected MNIST dimensions or counts"
        ).into());
    }

    // 读取第一张图片
    let pixels = rows * cols;
    let image_start = 16;
    let image_end = image_start + pixels;

    let image = images.get(image_start..image_end)
        .ok_or_else(|| io::Error::new(
            io::ErrorKind::InvalidData,
            "Image data is incomplete"
        ))?;

    // 第一张图片对应的标签
    let label = labels[8];

    println!("\nFirst image label: {}\n", label);

    // ASCII 图像渲染
    let chars = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];

    for row in 0..rows {
        for col in 0..cols {
            let pixel = image[row * cols + col] as usize;
            let index = pixel * (chars.len() - 1) / 255;

            print!("{}", chars[index]);
        }
        println!();
    }

    println!("\nImage successfully decoded!");

    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {}", error);
        std::process::exit(1);
    }
}
