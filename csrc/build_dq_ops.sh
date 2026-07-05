#!/bin/bash
# =============================================================================
# Build entry script for dynamic_quant standalone project
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

SOC_VERSION="${1:-ascend910b}"
CUSTOM_OPS="dynamic_quant"

# Map SOC_VERSION to build.sh's --soc argument
case "$SOC_VERSION" in
    ascend310p*)
        SOC_ARG="ascend310p"
        ;;
    ascend910b*)
        SOC_ARG="ascend910b"
        ;;
    ascend910_93*)
        SOC_ARG="ascend910_93"
        ;;
    ascend950*)
        SOC_ARG="ascend950"
        ;;
    *)
        echo "Unknown SOC_VERSION: $SOC_VERSION, using ascend910b"
        SOC_ARG="ascend910b"
        ;;
esac

echo "============================================"
echo "Building dynamic_quant"
echo "  SOC_VERSION: $SOC_VERSION"
echo "  SOC_ARG:     $SOC_ARG"
echo "  CUSTOM_OPS:  $CUSTOM_OPS"
echo "  ROOT_DIR:    $ROOT_DIR"
echo "============================================"

cd "$SCRIPT_DIR"

# Clean output directories
rm -rf output build_out

echo ""
echo "=== Step 1: Building CANN custom operator package ==="
bash build.sh --pkg --ops="$CUSTOM_OPS" --soc="$SOC_ARG"

echo ""
echo "=== Step 2: Installing to Python package directory ==="
CUSTOM_OPS_INSTALL_DIR="${ROOT_DIR}/dq_ops/_cann_ops_custom"
mkdir -p "$CUSTOM_OPS_INSTALL_DIR"

# Remove old install
find "$CUSTOM_OPS_INSTALL_DIR" -mindepth 1 -maxdepth 1 \
    ! -name '.gitkeep' \
    -exec rm -rf -- {} + 2>/dev/null || true

# Find and run the installer
shopt -s nullglob
installer_candidates=(./build/cann-ops-*.run)
shopt -u nullglob

if [ ${#installer_candidates[@]} -eq 0 ]; then
    echo "ERROR: No .run installer found in ./build/"
    ls -la ./build/ 2>/dev/null || echo "  (build/ directory does not exist)"
    exit 1
fi

echo "Found ${#installer_candidates[@]} installer(s):"
for f in "${installer_candidates[@]}"; do
    echo "  $(ls -lh "$f")"
done

chmod +x "${installer_candidates[0]}" || true
echo "Running installer: ${installer_candidates[0]}"
"${installer_candidates[0]}" --install-path="$CUSTOM_OPS_INSTALL_DIR"

echo ""
echo "=== Build complete ==="
echo "Installed to: $CUSTOM_OPS_INSTALL_DIR"
echo ""
echo "Installed files (maxdepth=3):"
find "$CUSTOM_OPS_INSTALL_DIR" -mindepth 1 -maxdepth 3 -print | sort | head -n 50
