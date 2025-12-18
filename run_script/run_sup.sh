#!/bin/bash
#SBATCH --partition=short-unkillable
#SBATCH --job-name=semi_sup
#SBATCH --output=logs/federated/%j.out
#SBATCH --error=logs/federated/%j.err
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40s:4

# Create logs directory
mkdir -p logs/federated

# Load modules (adjust according to your cluster)
module load python/3.10
source ~/.DTEvenv/bin/activate
module load cuda/12.6.0

# Timestamp for this grid search run
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/federated/${TIMESTAMP}.log"

echo "Starting federated learning grid search at $(date)" | tee -a $LOG_FILE
echo "Results will be logged to: $LOG_FILE"

# ============================================================================
# GRID SEARCH PARAMETERS
# ============================================================================

# Dataset options
# DATASETS=("10_cover" "11_donors" "13_fraud" "24_mnist")
DATASETS=("33_skin" "22_magic.gamma")

# Federated learning algorithms
# FL_ALGOS=("FedAvg")  # Options: FedAvg, FedProx, SCAFFOLD, MOON
# FL_ALGOS=("FedAvg" "FedProx" "SCAFFOLD" "MOON")
FL_ALGOS=("FedAvg")
# Client configuration
N_CLIENTS=(5)
N_ROUNDS=150

# Training parameters
CLIENT_EPOCHS=(5)
LEARNING_RATES=(2e-5)

# Non-IID parameters
ALPHA_NORMALS=(0.03 0.25 0.5 1.5 3.0 1000.0)
ALPHA_ANOMALY=10.0
ANOMALY_RATIO=0.01

NON_IID=1  # 0 for IID, 1 for Non-IID

# Algorithm-specific parameters
FEDPROX_MU=0.01
MOON_MU=1.0
MOON_TEMPERATURE=0.5

# Random seed
SEED=42

# ============================================================================
# MAIN GRID SEARCH LOOP
# ============================================================================

RUN_COUNT=0
TOTAL_RUNS=$((${#DATASETS[@]} * ${#FL_ALGOS[@]} * ${#N_CLIENTS[@]} * ${#CLIENT_EPOCHS[@]} * ${#LEARNING_RATES[@]} * ${#ALPHAS[@]}))

echo "Total planned runs: $TOTAL_RUNS" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE

# Loop through all parameter combinations
for DATASET in "${DATASETS[@]}"; do
    for FL_ALGO in "${FL_ALGOS[@]}"; do
        for N_CLIENT in "${N_CLIENTS[@]}"; do
            for CLIENT_EPOCH in "${CLIENT_EPOCHS[@]}"; do
                for LEARNING_RATE in "${LEARNING_RATES[@]}"; do
                    for ALPHA_NORMAL in "${ALPHA_NORMALS[@]}"; do
                        RUN_COUNT=$((RUN_COUNT + 1))
                        
                        echo "" | tee -a $LOG_FILE
                        echo "=========================================" | tee -a $LOG_FILE
                        echo "Run $RUN_COUNT / $TOTAL_RUNS" | tee -a $LOG_FILE
                        echo "Started at: $(date)" | tee -a $LOG_FILE
                        echo "=========================================" | tee -a $LOG_FILE
                        echo "DATASET=$DATASET" | tee -a $LOG_FILE
                        echo "FL_ALGORITHM=$FL_ALGO" | tee -a $LOG_FILE
                        echo "N_CLIENTS=$N_CLIENT" | tee -a $LOG_FILE
                        echo "N_ROUNDS=$N_ROUNDS" | tee -a $LOG_FILE
                        echo "CLIENT_EPOCHS=$CLIENT_EPOCH" | tee -a $LOG_FILE
                        echo "LEARNING_RATE=$LEARNING_RATE" | tee -a $LOG_FILE
                        echo "ALPHA=$ALPHA" | tee -a $LOG_FILE
                        echo "NON_IID=$NON_IID" | tee -a $LOG_FILE
                        echo "=========================================" | tee -a $LOG_FILE
                        
                        # Run the federated learning with current parameter combination
                        python ../runner_weak_supervised.py \
                            --seed $SEED \
                            --dataset $DATASET \
                            --FL_algo $FL_ALGO \
                            --n_client $N_CLIENT \
                            --n_rounds $N_ROUNDS \
                            --client_epochs $CLIENT_EPOCH \
                            --learning_rate $LEARNING_RATE \
                            --alpha_normal $ALPHA_NORMAL \
                            --alpha_anomaly $ALPHA_ANOMALY \
                            --anomaly_ratio $ANOMALY_RATIO \
                            --non_iid $NON_IID \
                            --fedprox_mu $FEDPROX_MU \
                            --moon_mu $MOON_MU \
                            --moon_temperature $MOON_TEMPERATURE \
                            2>&1 | tee -a $LOG_FILE
                        
                        # Check exit status
                        EXIT_CODE=$?
                        if [ $EXIT_CODE -eq 0 ]; then
                            echo "✓ Run $RUN_COUNT completed successfully at $(date)" | tee -a $LOG_FILE
                        else
                            echo "✗ Run $RUN_COUNT FAILED with exit code $EXIT_CODE at $(date)" | tee -a $LOG_FILE
                        fi
                        
                        # Add a small delay between runs
                        sleep 2
                    done
                done
            done
        done
    done
done

# ============================================================================
# FINAL SUMMARY
# ============================================================================

echo "" | tee -a $LOG_FILE
echo "=========================================" | tee -a $LOG_FILE
echo "GRID SEARCH COMPLETE" | tee -a $LOG_FILE
echo "=========================================" | tee -a $LOG_FILE
echo "Completed at: $(date)" | tee -a $LOG_FILE
echo "Total runs completed: $RUN_COUNT / $TOTAL_RUNS" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE
echo "=========================================" | tee -a $LOG_FILE

# Print location of results
echo "" | tee -a $LOG_FILE
echo "Results saved in: ./result/fedavg/" | tee -a $LOG_FILE
echo "" | tee -a $LOG_FILE