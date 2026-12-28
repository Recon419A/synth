use std::io;

/// A labelled image set in IDX format (MNIST, Fashion-MNIST, KMNIST).
pub struct MnistDataset {
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<u8>,
}

impl MnistDataset {
    pub fn load(images_path: &str, labels_path: &str) -> io::Result<Self> {
        let images = super::mixed::load_idx_images(images_path, false)?;
        let labels = super::mixed::load_idx_labels(labels_path)?;
        if images.len() != labels.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} images but {} labels", images.len(), labels.len()),
            ));
        }
        Ok(MnistDataset { images, labels })
    }
}
