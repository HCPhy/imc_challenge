#!/usr/bin/env bash
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$ROOT_DIR"

# Default to round_0 bot if not provided
BOT_PATH=${1:-rounds/round_0/example.py}

# Check if bot exists
if [ ! -f "$BOT_PATH" ]; then
    echo "Error: Bot file '$BOT_PATH' not found."
    exit 1
fi

# Generate a timestamped output directory
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
BOT_NAME=$(basename "$BOT_PATH" .py)
OUT_DIR="outputs/backtests/${TIMESTAMP}_${BOT_NAME}"

echo "=== Running backtester for bot: $BOT_PATH ==="
echo "Output directory: $OUT_DIR"

python3 scripts/run_backtest.py --bot "$BOT_PATH" --out "$OUT_DIR"

echo ""
echo "=== Plotting trades for each dataset ==="

# Find all run summary files from the output directory
for sum_file in "$OUT_DIR"/*/summary.json; do
    # Check if sum_file exists (in case no summary.json matched)
    [ -f "$sum_file" ] || continue
    
    DIR=$(dirname "$sum_file")
    
    # Extract prices_file from json using a small python inline extraction
    PRICES_FILE=$(python3 -c "import json; print(json.load(open('$sum_file'))['prices_file'])")
    FILLS_FILE="$DIR/fills.csv"
    
    echo "Processing $DIR"
    python3 backtester/plot_trades.py --prices "$PRICES_FILE" --fills "$FILLS_FILE" --out "$DIR/plots" --show
done

echo "Done!"
echo "Results and plots are saved in: $OUT_DIR"
# Also open the plots natively on macOS
open "$OUT_DIR"/*/plots/*.png 2>/dev/null || true
