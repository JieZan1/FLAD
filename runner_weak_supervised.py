import argparse
import numpy as np
import os
import pandas as pd
from typing import Dict, List
import json
from sklearn import metrics as skm
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # adds FedAD/
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))  # adds model/

from aggregation_algo import FedAvg, FedProx, Scaffold, MOON

from data import DataGenerator, federated_split_clustered, federated_split_hist_dirichlet, federated_split_xgboost, federated_split_anomalies_label_skew

from model import (
    VAE,
    ScoreMatching_dsm,

    DeepSVDD,
    RCA,
    DeepSAD,
    DevNet,
    PReNet,
    FeaWAD,
    REPEN,
    GOAD,
    RDP,
    ICL,
    SLAD,
    NeuTraL,
    DeepIsolationForest,
    RoSAS,
)

def low_density_anomalies(test_log_probs, num_anomalies):
    """Helper function for the F1-score, selects the num_anomalies lowest values of test_log_prob"""
    if num_anomalies == 0:
        return np.zeros(len(test_log_probs))
    anomaly_indices = np.argpartition(test_log_probs, num_anomalies-1)[:num_anomalies]
    preds = np.zeros(len(test_log_probs))
    preds[anomaly_indices] = 1
    return preds


def main(args):
    seed = args.seed
    n_client = args.n_client
    n_rounds = args.n_rounds
    non_iid = args.non_iid
    client_epochs = args.client_epochs
    
    anomaly_ratio = args.anomaly_ratio
    
    alpha_normal = args.alpha_normal
    alpha_anomaly = args.alpha_anomaly
    
    partition_approach = args.partition_approach
    dataset = args.dataset
    learning_rate = args.learning_rate
    FL_algo = args.FL_algo
    fedprox_mu = args.fedprox_mu
    moon_mu = args.moon_mu
    moon_temperature = args.moon_temperature
    
    ALGO = FedAvg
    if FL_algo == "FedAvg":
        pass
    elif FL_algo == "FedProx":
        ALGO = FedProx
    elif FL_algo == "SCAFFOLD":
        ALGO = Scaffold
    else: 
        ALGO = MOON
    
    model_dict = {}
    
    model_dict['DeepSAD'] = DeepSAD
    # model_dict['DevNet'] = DevNet
    model_dict['PReNet'] = PReNet 
    # model_dict['FeaWAD'] = FeaWAD
   
#     datasets_list = [
#     "10_cover", "11_donors", "12_fault", "13_fraud", "14_glass",
#     "15_Hepatitis", "16_http", "17_InternetAds", "18_Ionosphere", "19_landsat",
#     "1_ALOI", "20_letter", "21_Lymphography", "22_magic.gamma", "23_mammography",
#     "24_mnist", "25_musk", "26_optdigits", "27_PageBlocks", "28_pendigits",
#     "29_Pima", "2_annthyroid", "30_satellite", "31_satimage-2", "32_shuttle",
#     "33_skin", "34_smtp", "35_SpamBase", "36_speech", "37_Stamps",
#     "38_thyroid", "39_vertebral", "3_backdoor", "40_vowels", "41_Waveform",
#     "42_WBC", "43_WDBC", "44_Wilt", "45_wine", "46_WPBC",
#     "47_yeast", "4_breastw", "5_campaign", "6_cardio", "7_Cardiotocography",
#     "8_celeba","9_census"
# ]
    datagenerator = DataGenerator(seed=seed, test_size=0.2, normal=True) #"16_http", "19_landsat", "11_donors", "24_mnist",
    
    list_of_dataset = [[dataset]]#[datagenerator.dataset_list_classical,datagenerator.dataset_list_cv, datagenerator.dataset_list_nlp]
    
    for dataset_list in list_of_dataset:
        for dataset in dataset_list:
            datagenerator.dataset = dataset
            
            data = datagenerator.generator(
                scale=True, 
                la=0.0, 
                max_size=50000, 
                skm_scaler="Standard", 
                regular=True
            )
            
            X_train, y_train = data["X_train"], data["y_train"]
            X_test, y_test = data["X_test"], data["y_test"]

            anomaly_indices = np.where(y_test == 1)[0]
            X_test_anomalies = X_test[anomaly_indices]
            y_test_anomalies = y_test[anomaly_indices]

            if partition_approach == "together":
                # Calculate how many anomalies to move based on ratio
                num_anomalies_to_move = int(len(anomaly_indices) * anomaly_ratio)
                
                # Ensure we have at least n_client anomalies
                if num_anomalies_to_move < n_client:
                    num_anomalies_to_move = min(n_client, len(X_test_anomalies))
                
                np.random.seed(seed)  
                selected_indices = np.random.choice(len(X_test_anomalies), size=num_anomalies_to_move, replace=False)
                
                X_anomalies_to_add = X_test_anomalies[selected_indices]
                y_anomalies_to_add = y_test_anomalies[selected_indices]

                X_train = np.vstack([X_train, X_anomalies_to_add])
                y_train = np.hstack([y_train, y_anomalies_to_add])

                remaining_indices = np.delete(np.arange(len(X_test)), anomaly_indices[selected_indices])
                X_test = X_test[remaining_indices]
                y_test = y_test[remaining_indices]
                
                # First, do the clustering split
                client_splits, distances = federated_split_clustered(
                    X_train, 
                    y_train, 
                    n_clients=n_client, 
                    n_clusters=n_client,
                    random_state=seed, 
                    feature_alpha=alpha_normal,
                )
                
                # Ensure each client has at least one anomaly
                for client_id in range(n_client):
                    if client_id in client_splits:
                        Xi, yi, *rest = client_splits[client_id]
                        
                        if np.sum(yi == 1) == 0:
                            max_anomalies = 0
                            donor_client = None
                            for other_id in range(n_client):
                                if other_id != client_id and other_id in client_splits:
                                    _, yi_other, *_ = client_splits[other_id]
                                    num_anom = np.sum(yi_other == 1)
                                    if num_anom > max_anomalies:
                                        max_anomalies = num_anom
                                        donor_client = other_id
                            
                            if donor_client is not None:
                                Xi_donor, yi_donor, *rest_donor = client_splits[donor_client]
                                anomaly_idx = np.where(yi_donor == 1)[0][0]
                                
                                mask = np.ones(len(Xi_donor), dtype=bool)
                                mask[anomaly_idx] = False
                                client_splits[donor_client] = (Xi_donor[mask], yi_donor[mask], *rest_donor)
                                
                                Xi_new = np.vstack([Xi, Xi_donor[anomaly_idx:anomaly_idx+1]])
                                yi_new = np.hstack([yi, yi_donor[anomaly_idx:anomaly_idx+1]])
                                client_splits[client_id] = (Xi_new, yi_new, *rest)
            else:
                client_splits_normal, distances = federated_split_clustered(
                    X_train, 
                    y_train, 
                    n_clients=n_client, 
                    n_clusters=n_client,
                    random_state=seed, 
                    feature_alpha=alpha_normal,
                )
                client_splits_ano, distances_ano = federated_split_anomalies_label_skew(
                    X_test_anomalies,
                    y_anomalies=y_test_anomalies,
                    n_clients=n_client,
                    alpha=alpha_anomaly,
                    min_anomalies_per_client=1,
                    random_state=seed
                )
                
                client_splits = {}
                for client_id in range(n_client):
                    # Get normal data for this client
                    X_normal, y_normal = client_splits_normal[client_id]
                    
                    # Get anomaly data for this client
                    X_anomaly, y_anomaly = client_splits_ano[client_id]
                    
                    # Concatenate normal and anomaly data
                    X_combined = np.concatenate([X_normal, X_anomaly], axis=0)
                    y_combined = np.concatenate([y_normal, y_anomaly], axis=0)
                    
                    client_splits[client_id] = (X_combined, y_combined)
                    
                
            
            train_datasets = []
            for client_id in range(n_client):
                if client_id in client_splits:
                    Xi, yi, *_ = client_splits[client_id]
                    train_datasets.append((Xi, yi))
                else:
                    print(f"Warning: Client {client_id} has no data")
                    train_datasets.append((np.array([]).reshape(0, X_train.shape[1]), np.array([])))

            #For all models, use the same data
            for name, clf in model_dict.items():
                
                # Create results directory
                dir = f'./result/semi/{FL_algo}/{"noniid" if non_iid else "iid"}/'
                if not os.path.exists(dir):
                    os.makedirs(dir)
                
                # Create result storage
                results_file = os.path.join(dir, f"{name}_{n_client}_{dataset}.csv")
                
                # Load existing results if available
                try:
                    df_results = pd.read_csv(results_file, index_col=0)
                except:
                    df_results = pd.DataFrame(columns=[
                        'dataset', 'n_clients', 'non_iid', 'client_epochs', 'alpha_normal', 'alpha_abnormal',
                        'global_f1', 'global_aucroc', 'global_aucpr', 'JSD', 'MMD','HD' 
                    ])
                
                print(f"{'='*80}")
                print(f"Datasets: {dataset}")
                print(f"Model : {name}" )
                print(f"Client configurations: {n_client} clients")
                print(f"Rounds: {n_rounds}")
                print(f"Data distribution: {'Non-IID' if non_iid else 'IID'}")
                print(f"Seed: {seed}")
                print(f"{'='*80}\n")
                
                if non_iid: 
                    
                    # try:
                    algo = ALGO(
                        model_name=name,
                        dataset_name=dataset,
                        dataset=train_datasets,
                        n_clients=n_client,
                        n_rounds=n_rounds,
                        non_iid=non_iid,
                        client_epochs=client_epochs,
                        alpha=alpha_normal,
                        root_model=clf(random_state=seed, verbose=0, lr=learning_rate),
                        X_test=X_test,
                        Y_test=y_test,
                        mu=fedprox_mu,
                        moon_mu=moon_mu,
                        moon_temperature=moon_temperature,
                        log=False
                    )
            
                    _, loss = algo.train()
                    
                    test_results= algo.test(X_test, y_test)
                    
                    new_row = {
                        'dataset': dataset,
                        'n_clients': n_client,
                        'client_epochs': client_epochs, 
                        'alpha_normal': alpha_normal,
                        'alpha_abnormal': alpha_anomaly,
                        'non_iid': non_iid,
                        'global_f1': test_results['f1_score'] ,
                        'global_aucroc': test_results['auc_roc'],
                        'global_aucpr': test_results['auc_pr'],
                        'JSD' : distances["jsd"],
                        'MMD' : distances["mmd"],
                        'HD' : distances["hd"],
                        "Loss" : loss
                    }
                
                    df_results = pd.concat([df_results, pd.DataFrame([new_row])], ignore_index=True)
                    df_results.to_csv(results_file)
                    
                    print(f"Global AUC-PR: {test_results['auc_pr']:.4f}")
                        
                    # except Exception as e:
                    #     print(f"  ERROR: {str(e)}")
                    #     continue
                        
                    # Print final summary
                    print(f"\n{'='*80}")
                    print(f"EXPERIMENT COMPLETE")
                    print(f"{'='*80}")
                    print(f"Results saved to: {results_file}")
                    print(f"{'='*80}\n")
                    
                    # Print summary statistics
                    if len(df_results) > 0:
                        print(f"Summary Statistics:")
                        print(f"  Configurations tested: {len(df_results)}")
                        print(f"  Avg Global F1: {df_results['global_f1'].mean():.4f} ± {df_results['global_f1'].std():.4f}")
                        
                else:
                    model = clf(random_state=seed, verbose=0, lr=learning_rate)
                    _, loss = model.fit(data['X_train'],training_epochs=n_rounds, batch_size=128)
                    
                    score = model.predict_score(X_test)
        
                    indices = np.arange(len(y_test))
                    num_anomalies = len(indices[y_test == 1])
                    
                    if num_anomalies > 0:
                        p = low_density_anomalies(-score, num_anomalies)
                        f1_score = skm.f1_score(y_test, p)
                        aucroc = skm.roc_auc_score(y_test, score)
                        auc_pr = skm.average_precision_score(y_test, score)
                        
                    new_row = {
                        'dataset': dataset,
                        'n_clients': n_client,
                        'client_epochs': client_epochs, 
                        'alpha_normal': alpha_normal,
                        'alpha_abnormal': alpha_anomaly,
                        'non_iid': non_iid,
                        'global_f1': f1_score ,
                        'global_aucroc': aucroc,
                        'global_aucpr': auc_pr,
                        'JSD' : 0.0,
                        'MMD' : 0.0,
                        'HD' : 0.0,
                        "Loss" : loss
                    }
                    
                    df_results = pd.concat([df_results, pd.DataFrame([new_row])], ignore_index=True)
                    df_results.to_csv(results_file)
                    
                    print(f"\n{'='*80}")
                    print(f"EXPERIMENT COMPLETE: AUCPR {auc_pr}")
                    print(f"{'='*80}")
                    print(f"Results saved to: {results_file}")
                    print(f"{'='*80}\n")
                     
                    

if __name__ == "__main__":
    
    
    parser = argparse.ArgumentParser(description='Federated Learning Runner')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--n_client', type=int, default=5,
                        help='client numbers to test (e.g., 3 5 10)')
    parser.add_argument('--n_rounds', type=int, default=100,
                        help='Number of federated rounds')
    parser.add_argument('--client_epochs', type=int, default=5,
                        help='Total training epochs')
    
    parser.add_argument('--anomaly_ratio', type=float, default=0.01,
                        help='percentage of anomaly to include in the training set')
    parser.add_argument('--alpha_normal', type=float, default=0.3,
                        help='alpha for dirichlet')
    parser.add_argument('--alpha_anomaly', type=float, default=0.3,
                        help='alpha for dirichlet')
    parser.add_argument('--partition_approach', type=str, default="together",
                        help='partition anomaly together or seperately')
    
    
    parser.add_argument('--non_iid', type=int, default=1,
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--dataset', type=str, default="33_skin",
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--FL_algo', type=str, default="FedAvg",
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--fedprox_mu', type=float, default=0.01,
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--moon_mu', type=float, default=1.0,
                        help='0 for IID, 1 for Non-IID')
    parser.add_argument('--moon_temperature', type=float, default=0.5,
                        help='0 for IID, 1 for Non-IID')

    args = parser.parse_args()
    
    main(args)