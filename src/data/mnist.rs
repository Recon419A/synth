use byteorder::{BigEndian, ReadBytesExt};
use std::fs::File;
use std::io::{BufReader, Read};

pub struct MnistDataset {
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<u8>,
}

impl MnistDataset {
    pub fn load(images_path: &str, labels_path: &str) -> std::io::Result<Self> {
        // Load images
        let mut img_reader = BufReader::new(File::open(images_path)?);
        let magic = img_reader.read_u32::<BigEndian>()?;
        assert_eq!(magic, 2051, "Invalid MNIST image file magic number");
        let count = img_reader.read_u32::<BigEndian>()? as usize;
        let rows = img_reader.read_u32::<BigEndian>()? as usize;
        let cols = img_reader.read_u32::<BigEndian>()? as usize;
        let pixel_count = rows * cols;

        let mut images = Vec::with_capacity(count);
        let mut buf = vec![0u8; pixel_count];
        for _ in 0..count {
            img_reader.read_exact(&mut buf)?;
            let floats: Vec<f32> = buf.iter().map(|&b| b as f32 / 255.0).collect();
            images.push(floats);
        }

        // Load labels
        let mut lbl_reader = BufReader::new(File::open(labels_path)?);
        let magic = lbl_reader.read_u32::<BigEndian>()?;
        assert_eq!(magic, 2049, "Invalid MNIST label file magic number");
        let label_count = lbl_reader.read_u32::<BigEndian>()? as usize;
        assert_eq!(count, label_count, "Image and label count mismatch");

        let mut labels = vec![0u8; label_count];
        lbl_reader.read_exact(&mut labels)?;

        Ok(MnistDataset { images, labels })
    }
}
