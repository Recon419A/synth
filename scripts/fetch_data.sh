#!/usr/bin/env bash
# Download MNIST, Fashion-MNIST and KMNIST (train + official test) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
fetch() { # url dest
  [ -s "data/$2" ] && return
  curl -sfL --retry 3 "$1" | gunzip > "data/$2.part" && mv "data/$2.part" "data/$2"
  echo "data/$2"
}
for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  fetch "https://storage.googleapis.com/cvdf-datasets/mnist/$f-ubyte.gz" "$f-ubyte"
  fetch "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f-ubyte.gz" "fashion-$f-ubyte"
  fetch "http://codh.rois.ac.jp/kmnist/dataset/kmnist/$f-ubyte.gz" "kmnist-$f-ubyte"
done
