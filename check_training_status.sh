#!/bin/bash
# Quick training status checker

echo "================================================================================"
echo "MARIO RL - TRAINING STATUS"
echo "================================================================================"
echo ""

# Check if training is running
if pgrep -f "train_optimized_fixed.py" > /dev/null; then
    echo "✓ Training is RUNNING"
    echo ""

    # Get the latest log file
    LOG_FILE="training_fixed_run_resumed.log"

    if [ -f "$LOG_FILE" ]; then
        echo "Latest progress:"
        echo "--------------------------------------------------------------------------------"
        # Show last few lines with episode numbers
        tail -50 "$LOG_FILE" | grep -E "Training:|New best|COMPLETED|Episode [0-9]+/" | tail -10
        echo "--------------------------------------------------------------------------------"
        echo ""

        # Show any new best X positions
        echo "Best X positions achieved:"
        grep "New best X:" "$LOG_FILE" | tail -5
        echo ""

        # Show any completions
        COMPLETIONS=$(grep -c "LEVEL COMPLETED" "$LOG_FILE" 2>/dev/null || echo "0")
        echo "Level completions so far: $COMPLETIONS"
        echo ""
    fi

    # Show current episode from process
    CURRENT_EP=$(tail -1 "$LOG_FILE" | grep -oP 'Training:\s+\K[0-9]+' | head -1)
    if [ ! -z "$CURRENT_EP" ]; then
        PERCENT=$(echo "scale=1; $CURRENT_EP * 100 / 10000" | bc)
        echo "Current episode: ~$CURRENT_EP / 10,000 ($PERCENT%)"
    fi

else
    echo "✗ Training is NOT running"
    echo ""
    echo "To restart training from last checkpoint:"
    echo "  python train_optimized_fixed.py --checkpoint checkpoints_fixed/dqn_checkpoint_ep<XXX>.pt --episodes 10000"
fi

echo ""
echo "================================================================================"
echo "CHECKPOINTS"
echo "================================================================================"
echo ""

# List available checkpoints
if [ -d "checkpoints_fixed" ]; then
    echo "Available checkpoints:"
    ls -lht checkpoints_fixed/ | head -10
fi

echo ""
echo "================================================================================"
echo "USEFUL COMMANDS"
echo "================================================================================"
echo ""
echo "View live training log:"
echo "  tail -f training_fixed_run_resumed.log"
echo ""
echo "Check for level completions:"
echo "  grep 'LEVEL COMPLETED' training_fixed_run_resumed.log"
echo ""
echo "See all best X positions:"
echo "  grep 'New best X:' training_fixed_run_resumed.log"
echo ""
echo "Stop training:"
echo "  pkill -f train_optimized_fixed.py"
echo ""
echo "================================================================================"
