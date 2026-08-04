import pandas as pd
import pm4py
from difflib import SequenceMatcher

def find_best_match(activity: str, model_labels: list) -> str:
    """Matches CSV activity names to BPMN model node names using similarity string matching."""
    best_match = activity
    highest_ratio = 0.0
    
    for label in model_labels:
        ratio = SequenceMatcher(None, activity.lower(), label.lower()).ratio()
        if ratio > highest_ratio:
            highest_ratio = ratio
            best_match = label
            
    # If match confidence is above 40%, align them
    return best_match if highest_ratio > 0.4 else activity

def analyze_process_conformance(event_log_path: str, bpmn_path: str):
    print(f"1. Loading Event Log from '{event_log_path}'...")
    df = pd.read_csv(event_log_path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    print(f"2. Parsing BPMN Model from '{bpmn_path}'...")
    bpmn_model = pm4py.read_bpmn(bpmn_path)
    net, initial_marking, final_marking = pm4py.convert_to_petri_net(bpmn_model)

    # Extract all node labels from the BPMN Petri Net
    bpmn_labels = [trans.label for trans in net.transitions if trans.label is not None]

    print("3. Aligning Event Log labels with BPMN Model labels...")
    df['Activity'] = df['Activity'].apply(lambda act: find_best_match(act, bpmn_labels))

    event_log = pm4py.format_dataframe(
        df, 
        case_id='Case_ID', 
        activity_key='Activity', 
        timestamp_key='Timestamp'
    )

    print("4. Computing Conformance Metrics (Token-Based Replay)...")
    fitness_results = pm4py.fitness_token_based_replay(
        event_log, net, initial_marking, final_marking
    )
    
    precision_score = pm4py.precision_token_based_replay(
        event_log, net, initial_marking, final_marking
    )

    print("      PROCESS CONFORMANCE RESULTS        ")
    print(f" Average Log Fitness:  {fitness_results['log_fitness']:.4f} ({fitness_results['log_fitness']*100:.2f}%)")
    print(f" Model Precision:      {precision_score:.4f} ({precision_score*100:.2f}%)")
    print("==========================================")

    return fitness_results, precision_score


if __name__ == "__main__":
    event_log_file = "dataset/event_log_holiday.csv"
    bpmn_file = "dataset/process_holiday.bpmn"

    try:
        analyze_process_conformance(event_log_file, bpmn_file)
    except Exception as e:
        print(f"\nExecution Error: {e}")