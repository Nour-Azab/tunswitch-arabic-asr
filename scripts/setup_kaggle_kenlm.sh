#!/usr/bin/env bash
# Setup KenLM + pyctcdecode on Kaggle (Python 3.13 + numpy 2.x) without breaking numpy.
set -euo pipefail

echo "Installing system build dependencies for KenLM..."
if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq cmake build-essential libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev ffmpeg
fi

pip install -q cython pyyaml jiwer pygtrie
pip install -q --no-deps pyctcdecode

WORK_DIR="${1:-/tmp/kenlm_build}"
rm -rf "$WORK_DIR"
git clone --depth 1 https://github.com/kpu/kenlm.git "$WORK_DIR"

mkdir -p "$WORK_DIR/build"
cd "$WORK_DIR/build"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" lmplz build_binary

# Install lmplz and build_binary onto PATH
install -m 755 "$WORK_DIR/build/bin/lmplz" /usr/local/bin/lmplz
install -m 755 "$WORK_DIR/build/bin/build_binary" /usr/local/bin/build_binary

# Regenerate Cython bindings for Python 3.13 and install without touching numpy 2.x
cd "$WORK_DIR"
if [ -f "python/kenlm.pyx" ]; then
    cython --cplus -3 python/kenlm.pyx
fi
pip install --no-build-isolation --no-deps -q .

python -c "import kenlm, pyctcdecode, numpy; print('kenlm ok, numpy:', numpy.__version__)"
echo "KenLM setup complete."
