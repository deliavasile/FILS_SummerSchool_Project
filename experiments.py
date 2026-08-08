import os
import json
import time
import random
import numpy as np
import pandas as pd
import pm4py
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Optional

# Initialize local LM Studio client
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

SOP_FILE = "dataset/sop_holiday.txt"
CSV_FILE = "dataset/event_log_holiday.csv"


#  Noise Injection Functions 

def inject_log_noise(csv_path: str, noise_ratio: float = 0.2) -> pd.DataFrame:
    """
    Injects synthetic noise into event logs by randomly dropping rows 
    and shuffling event order within cases.
    """
    df = pd.read_csv(csv_path)
    num_drop = int(len(df) * noise_ratio)
    
    # Randomly drop events
    drop_indices = random.sample(list(df.index), num_drop)
    df_noisy = df.drop(drop_indices).reset_index(drop=True)
    
    # Randomly swap adjacent events to simulate out-of-order logging
    for i in range(len(df_noisy) - 1):
        if random.random() < noise_ratio and df_noisy.loc[i, 'Case_ID'] == df_noisy.loc[i+1, 'Case_ID']:
            temp = df_noisy.loc[i, 'Activity']
            df_noisy.loc[i, 'Activity'] = df_noisy.loc[i+1, 'Activity']
            df_noisy.loc[i+1, 'Activity'] = temp
            
    return df_noisy


def inject_text_noise(sop_text: str) -> str:
    """
    Injects semantic noise and typos into SOP text to simulate poor documentation quality.
    """
    typos = {
        "Submit": "Submittt",
        "Evaluate": "Evalute",
        "request": "reqest",
        "manager": "mngr",
        "approval": "apprvl"
    }
    noisy_text = sop_text
    for key, val in typos.items():
        if random.random() > 0.3:
            noisy_text = noisy_text.replace(key, val)
    return noisy_text


#  Benchmark Suite 

def run_log_robustness_experiment():
    print("\n--- Running Experiment 1: Log Noise Resilience ---")
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4]
    results = []

    for noise in noise_levels:
        noisy_df = inject_log_noise(CSV_FILE, noise_ratio=noise)
        
        # Prepare for PM4Py
        noisy_df['Timestamp'] = pd.to_datetime(noisy_df['Timestamp'])
        noisy_df_renamed = noisy_df.rename(columns={
            'Case_ID': 'case:concept:name',
            'Activity': 'concept:name',
            'Timestamp': 'time:timestamp'
        })
        
        # Cast case ID column to string to fix PM4Py type exception
        noisy_df_renamed['case:concept:name'] = noisy_df_renamed['case:concept:name'].astype(str)
        
        event_log = pm4py.convert_to_event_log(noisy_df_renamed)
        net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(event_log)
        
        try:
            fitness_res = pm4py.fitness_token_based_replay(event_log, net, initial_marking, final_marking)
            fitness = fitness_res['log_fitness']
        except Exception:
            fitness = 0.0
            
        results.append((noise, fitness))
        print(f"  -> Noise Level: {int(noise*100)}% | Log Replay Fitness: {fitness:.4f}")

    return results


def run_latency_profiling(iterations: int = 5):
    print(f"\n--- Running Experiment 2: End-to-End Latency Profiling ({iterations} Runs) ---")
    latencies = []

    if os.path.exists(SOP_FILE):
        with open(SOP_FILE, "r") as f:
            sop_text = f.read()

        for i in range(iterations):
            start = time.time()
            prompt = f"Extract process entities from this SOP into structured JSON format:\n\n{sop_text}"
            _ = client.chat.completions.create(
                model="meta-llama-3.1-8b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            elapsed = time.time() - start
            latencies.append(elapsed)
            print(f"  -> Run {i+1}/{iterations}: {elapsed:.2f}s")

        mean_lat = np.mean(latencies)
        std_lat = np.std(latencies)
        print(f"\nLatency Profiling Results:")
        print(f"  -> Mean Latency: {mean_lat:.2f}s")
        print(f"  -> Standard Deviation: {std_lat:.2f}s")
    else:
        print(f"File {SOP_FILE} not found. Skipping latency profiling.")


if __name__ == "__main__":
    print("     NS-BPMN-AGENT EXPERIMENTAL SUITE     ")
    
    run_log_robustness_experiment()
    run_latency_profiling(iterations=3)
    
    print("\n")
    print("      EXPERIMENTAL SUITE COMPLETE        ")