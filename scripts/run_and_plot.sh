#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$ROOT_DIR"

usage() {
    cat <<'EOF'
Usage:
  ./scripts/run_and_plot.sh [BOT_PATH] [options]
  ./scripts/run_and_plot.sh --bot rounds/round_1/bot.py --round 1
# TODO: fix this path

Options:
  --bot PATH        Bot file to run. Positional BOT_PATH also works.
  --round N         Round number to replay. If omitted, inferred from rounds/round_N/.
  --out DIR         Output directory. Defaults to timestamped outputs/backtests/... folder.
  --product NAME    Plot only one product.
  --no-bid-ask      Hide best bid/ask overlays in plots.
  --annotate-qty    Show fill quantities next to plot markers.
  --no-show         Do not call matplotlib interactive show().
  --no-open         Do not open generated png files at the end.
  -h, --help        Show this help.

Examples:
  ./scripts/run_and_plot.sh rounds/round_1/bot.py
  ./scripts/run_and_plot.sh rounds/round_1/bot.py --round 1 --product ASH_COATED_OSMIUM
  ./scripts/run_and_plot.sh --bot rounds/round_1/bot.py --no-show --no-open
EOF
}

PYTHON_BIN=${PYTHON:-python3}
BOT_PATH=""
OUT_DIR=""
ROUND_ARGS=()
PLOT_ARGS=()
SHOW_PLOTS=1
OPEN_PLOTS=1

export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-imc}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/tmp/imc-cache}
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bot)
            BOT_PATH=${2:-}
            shift 2
            ;;
        --round)
            ROUND_ARGS+=(--round "${2:-}")
            shift 2
            ;;
        --out)
            OUT_DIR=${2:-}
            shift 2
            ;;
        --product)
            PLOT_ARGS+=(--product "${2:-}")
            shift 2
            ;;
        --no-bid-ask|--annotate-qty)
            PLOT_ARGS+=("$1")
            shift
            ;;
        --no-show)
            SHOW_PLOTS=0
            shift
            ;;
        --no-open)
            OPEN_PLOTS=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --*)
            echo "Error: unknown option '$1'"
            usage
            exit 1
            ;;
        *)
            if [[ -z "$BOT_PATH" ]]; then
                BOT_PATH=$1
                shift
            else
                echo "Error: unexpected positional argument '$1'"
                usage
                exit 1
            fi
            ;;
    esac
done

# Default to round_0 example bot if not provided.
BOT_PATH=${BOT_PATH:-rounds/round_0/example.py}

if [[ ${#ROUND_ARGS[@]} -eq 0 && "$BOT_PATH" =~ rounds/round_([0-9]+)($|/) ]]; then
    ROUND_ARGS+=(--round "${BASH_REMATCH[1]}")
fi

# Check if bot exists
if [ ! -f "$BOT_PATH" ]; then
    echo "Error: Bot file '$BOT_PATH' not found."
    exit 1
fi

# Generate a timestamped output directory
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
BOT_NAME=$(basename "$BOT_PATH" .py)
if [[ -z "$OUT_DIR" ]]; then
    ROUND_NAME=$(basename "$(dirname "$BOT_PATH")")
    OUT_DIR="outputs/backtests/${TIMESTAMP}_${ROUND_NAME}_${BOT_NAME}"
fi

echo "=== Running backtester for bot: $BOT_PATH ==="
if [[ ${#ROUND_ARGS[@]} -gt 0 ]]; then
    echo "Round filter: ${ROUND_ARGS[*]}"
else
    echo "Round filter: none; all discovered rounds will be replayed"
fi
echo "Output directory: $OUT_DIR"

"$PYTHON_BIN" scripts/run_backtest.py --bot "$BOT_PATH" --out "$OUT_DIR" "${ROUND_ARGS[@]}"

echo ""
echo "=== Plotting trades for each dataset ==="

# Find all run summary files from the output directory
for sum_file in "$OUT_DIR"/*/summary.json; do
    # Check if sum_file exists (in case no summary.json matched)
    [ -f "$sum_file" ] || continue
    
    DIR=$(dirname "$sum_file")
    
    # Extract prices_file from json using a small python inline extraction.
    PRICES_FILE=$("$PYTHON_BIN" -c "import json; print(json.load(open('$sum_file'))['prices_file'])")
    FILLS_FILE="$DIR/fills.csv"
    EQUITY_FILE="$DIR/equity_curve.csv"
    
    echo "Processing $DIR"
    SHOW_ARGS=()
    if [[ "$SHOW_PLOTS" -eq 1 ]]; then
        SHOW_ARGS+=(--show)
    fi
    "$PYTHON_BIN" backtester/plot_trades.py \
        --prices "$PRICES_FILE" \
        --fills "$FILLS_FILE" \
        --equity "$EQUITY_FILE" \
        --out "$DIR/plots" \
        "${PLOT_ARGS[@]}" \
        "${SHOW_ARGS[@]}"
done

echo "Done!"
echo "Results and plots are saved in: $OUT_DIR"

# Also open the plots natively on macOS when requested.
if [[ "$OPEN_PLOTS" -eq 1 ]] && command -v open >/dev/null 2>&1; then
    open "$OUT_DIR"/*/plots/*.png 2>/dev/null || true
fi
