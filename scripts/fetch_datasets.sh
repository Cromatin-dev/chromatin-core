#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Chromatin Core — Public Benchmark Corpus Fetcher
# Downloads open scientific & systems corpora used in reproducible benchmarks:
#   1. Silesia Compression Corpus (~202 MiB unpacked: dickens, mozilla, xml, osdb, etc.)
#   2. OpenStack Loghub Corpus (nova.log, cinder.log)
#   3. NCBI SRA SRR1810902 (732.71 MiB high-entropy genomic sequence dump, optional)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${CHROMATIN_DATASETS_DIR:-${REPO_ROOT}/datasets}"
LIGHT_MODE=0

for arg in "$@"; do
    case "$arg" in
        --light)
            LIGHT_MODE=1
            ;;
        -h|--help)
            echo "Usage: $0 [--light]"
            echo "  --light   Skip the 732 MiB NCBI SRA download (fetch Silesia + OpenStack only)."
            echo "Environment:"
            echo "  CHROMATIN_DATASETS_DIR  Target directory (default: ./datasets)"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

for cmd in unzip tar; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Required utility '$cmd' is not installed." >&2
        exit 1
    fi
done

trap 'rm -f "${DATA_DIR}"/*/*.tmp 2>/dev/null || true' EXIT

download_file() {
    local url="$1"
    local dest="$2"
    if [[ -f "$dest" && -s "$dest" ]]; then
        echo "[SKIP] Already exists: $dest"
        return 0
    fi
    echo "[FETCH] $url -> $dest"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --progress-bar "$url" -o "${dest}.tmp"
        mv "${dest}.tmp" "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress "$url" -O "${dest}.tmp"
        mv "${dest}.tmp" "$dest"
    else
        echo "[ERROR] Neither curl nor wget is installed." >&2
        exit 1
    fi
}

mkdir -p "${DATA_DIR}/silesia_corpus" "${DATA_DIR}/openstack_corpus" "${DATA_DIR}/sra"

# 1. Silesia Corpus (Matt Mahoney)
SILESIA_URL="https://mattmahoney.net/dc/silesia.zip"
SILESIA_ZIP="${DATA_DIR}/silesia_corpus/silesia.zip"
if [[ -f "$SILESIA_ZIP" ]] && ! unzip -tq "$SILESIA_ZIP" >/dev/null 2>&1; then
    echo "[WARN] Corrupted archive detected, re-downloading: $SILESIA_ZIP"
    rm -f "$SILESIA_ZIP"
fi
download_file "$SILESIA_URL" "$SILESIA_ZIP"
if [[ ! -f "${DATA_DIR}/silesia_corpus/mozilla" ]]; then
    echo "[UNZIP] Extracting Silesia Corpus..."
    unzip -q -o "$SILESIA_ZIP" -d "${DATA_DIR}/silesia_corpus"
fi

# 2. OpenStack Loghub (Zenodo archive)
OPENSTACK_URL="https://zenodo.org/records/8196385/files/OpenStack.tar.gz?download=1"
OPENSTACK_TAR="${DATA_DIR}/openstack_corpus/OpenStack.tar.gz"
if [[ -f "$OPENSTACK_TAR" ]] && ! tar -tzf "$OPENSTACK_TAR" >/dev/null 2>&1; then
    echo "[WARN] Corrupted archive detected, re-downloading: $OPENSTACK_TAR"
    rm -f "$OPENSTACK_TAR"
fi
download_file "$OPENSTACK_URL" "$OPENSTACK_TAR"
if [[ ! -f "${DATA_DIR}/openstack_corpus/OpenStack_2k.log" && ! -d "${DATA_DIR}/openstack_corpus/OpenStack_log_files" ]]; then
    echo "[UNTAR] Extracting OpenStack Loghub..."
    tar -xzf "$OPENSTACK_TAR" -C "${DATA_DIR}/openstack_corpus"
fi

# 3. High-entropy genomic stream (NCBI SRA SRR1810902)
if [[ "$LIGHT_MODE" -eq 0 ]]; then
    SRA_URL="https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR1810902/SRR1810902"
    SRA_FILE="${DATA_DIR}/sra/SRR1810902"
    download_file "$SRA_URL" "$SRA_FILE"
else
    echo "[INFO] --light mode active: skipping SRR1810902 (732 MiB)."
fi

BENCH_SCRIPT="benchmarks/bench_corpus_mix.py"
if [[ ! -f "${REPO_ROOT}/${BENCH_SCRIPT}" && -f "${REPO_ROOT}/tests/bench_corpus_mix.py" ]]; then
    BENCH_SCRIPT="tests/bench_corpus_mix.py"
fi

echo "----------------------------------------------------------------------"
echo "[OK] Benchmark datasets ready in: ${DATA_DIR}"
echo "Run C-FFI benchmark with:"
echo "  CHROMATIN_DATASETS_DIR=${DATA_DIR} python3 ${BENCH_SCRIPT}"
