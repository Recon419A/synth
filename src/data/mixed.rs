//! Mixed-dataset loader: combine MNIST, Fashion-MNIST, KMNIST, and/or
//! EMNIST balanced into a single 28x28 grayscale classification task with
//! disjoint label spaces (each dataset's classes get offset so combined
//! tasks have a higher class count). Used by Group B as a complexity dial.

use std::fs::File;
use std::io::{BufReader, Read};

const IMG_W: usize = 28;
const IMG_SIZE: usize = IMG_W * IMG_W;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetKind {
    Mnist,
    FashionMnist,
    Kmnist,
    EmnistBalanced,
}

impl DatasetKind {
    pub fn n_classes(&self) -> usize {
        match self {
            DatasetKind::Mnist | DatasetKind::FashionMnist | DatasetKind::Kmnist => 10,
            DatasetKind::EmnistBalanced => 47,
        }
    }

    /// EMNIST IDX files store images column-major (rotated 90° + flipped vs.
    /// the MNIST convention). Need to transpose at load.
    pub fn transpose(&self) -> bool {
        matches!(self, DatasetKind::EmnistBalanced)
    }

    pub fn images_path(&self) -> &'static str {
        match self {
            DatasetKind::Mnist => "data/train-images-idx3-ubyte",
            DatasetKind::FashionMnist => "data/fashion-train-images-idx3-ubyte",
            DatasetKind::Kmnist => "data/kmnist-train-images-idx3-ubyte",
            DatasetKind::EmnistBalanced => "data/emnist-balanced-train-images-idx3-ubyte",
        }
    }

    pub fn labels_path(&self) -> &'static str {
        match self {
            DatasetKind::Mnist => "data/train-labels-idx1-ubyte",
            DatasetKind::FashionMnist => "data/fashion-train-labels-idx1-ubyte",
            DatasetKind::Kmnist => "data/kmnist-train-labels-idx1-ubyte",
            DatasetKind::EmnistBalanced => "data/emnist-balanced-train-labels-idx1-ubyte",
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            DatasetKind::Mnist => "mnist",
            DatasetKind::FashionMnist => "fashion",
            DatasetKind::Kmnist => "kmnist",
            DatasetKind::EmnistBalanced => "emnist",
        }
    }
}

pub struct DatasetSplit {
    pub train_images: Vec<Vec<f32>>,
    pub train_labels: Vec<u32>,
    pub test_images: Vec<Vec<f32>>,
    pub test_labels: Vec<u32>,
    pub n_classes: usize,
    pub kinds: Vec<DatasetKind>,
}

impl DatasetSplit {
    /// Load the requested datasets, taking `train_fraction` of each as the
    /// train split (the rest is test). Labels are offset so each dataset's
    /// classes occupy a disjoint range in the combined label space.
    pub fn load(kinds: &[DatasetKind], train_fraction: f32) -> std::io::Result<Self> {
        let mut s = DatasetSplit {
            train_images: Vec::new(),
            train_labels: Vec::new(),
            test_images: Vec::new(),
            test_labels: Vec::new(),
            n_classes: 0,
            kinds: kinds.to_vec(),
        };
        let mut offset: u32 = 0;
        for &kind in kinds {
            let imgs = load_idx_images(kind.images_path(), kind.transpose())?;
            let lbls = load_idx_labels(kind.labels_path())?;
            assert_eq!(imgs.len(), lbls.len());
            let n = imgs.len();
            let train_n = (n as f32 * train_fraction) as usize;
            for (i, (img, lbl)) in imgs.into_iter().zip(lbls).enumerate() {
                let mixed_lbl = lbl as u32 + offset;
                if i < train_n {
                    s.train_images.push(img);
                    s.train_labels.push(mixed_lbl);
                } else {
                    s.test_images.push(img);
                    s.test_labels.push(mixed_lbl);
                }
            }
            offset += kind.n_classes() as u32;
        }
        s.n_classes = offset as usize;
        Ok(s)
    }

    pub fn task_label(&self) -> String {
        let parts: Vec<&'static str> = self.kinds.iter().map(|k| k.short_name()).collect();
        parts.join("+")
    }
}

pub fn load_idx_images(path: &str, transpose: bool) -> std::io::Result<Vec<Vec<f32>>> {
    let mut r = BufReader::new(File::open(path)?);
    let magic = read_u32(&mut r)?;
    assert_eq!(magic, 2051, "bad image magic in {}: {}", path, magic);
    let count = read_u32(&mut r)? as usize;
    let rows = read_u32(&mut r)? as usize;
    let cols = read_u32(&mut r)? as usize;
    assert_eq!(rows, IMG_W);
    assert_eq!(cols, IMG_W);
    let mut buf = vec![0u8; IMG_SIZE];
    let mut imgs = Vec::with_capacity(count);
    for _ in 0..count {
        r.read_exact(&mut buf)?;
        let img: Vec<f32> = if transpose {
            // EMNIST: stored column-major. Transpose so pixel (r, c) is at r*cols+c.
            let mut out = vec![0.0f32; IMG_SIZE];
            for c in 0..cols {
                for ri in 0..rows {
                    out[ri * cols + c] = buf[c * rows + ri] as f32 / 255.0;
                }
            }
            out
        } else {
            buf.iter().map(|&b| b as f32 / 255.0).collect()
        };
        imgs.push(img);
    }
    Ok(imgs)
}

pub fn load_idx_labels(path: &str) -> std::io::Result<Vec<u8>> {
    let mut r = BufReader::new(File::open(path)?);
    let magic = read_u32(&mut r)?;
    assert_eq!(magic, 2049, "bad label magic in {}: {}", path, magic);
    let count = read_u32(&mut r)? as usize;
    let mut labels = vec![0u8; count];
    r.read_exact(&mut labels)?;
    Ok(labels)
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}
