import pandas as pd
import pm4py
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Literal
from extractor import BPMNIntermediateRepresentation

# Define schema for optimised process IR
class OptimizationRecommendation(BaseModel):
    bottleneck_identified: str = Field(description="Description of the bottleneck found in event logs")
    cause_of_delay: str = Field(description="Explanation of why this bottleneck occurs")
    proposed_change: str = Field(description="Counterfactual workflow modification")
    estimated_time_saving_percent: float = Field(description="Simulated throughput time improvement (%)")
    estimated_cost_saving_percent: float = Field(description="Simulated operational cost reduction (%)")

class OptimizedProcessOutput(BaseModel):
    recommendation: OptimizationRecommendation
    optimized_process_ir: BPMNIntermediateRepresentation

# pm4py bottleneck extraction
def extract_process_bottlenecks(event_log_path: str) -> dict:
    """
    Uses PM4Py to calculate activity performance and delay metrics from event logs.
    """
    df = pd.read_csv(event_log_path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    
    event_log = pm4py.format_dataframe(
        df, 
        case_id='Case_ID', 
        activity_key='Activity', 
        timestamp_key='Timestamp'
    )

    # Calculate average throughput time per case
    case_durations = pm4py.get_all_case_durations(event_log)
    avg_case_duration_hours = (sum(case_durations) / len(case_durations)) / 3600 if case_durations else 0

    # Calculate performance transitions between activities
    performance_graph = pm4py.discover_performance_dfg(event_log)
    
    delays = []
    if isinstance(performance_graph, tuple) and len(performance_graph) >= 1:
        dfg_perf = performance_graph[0]
        for (act1, act2), stats in dfg_perf.items():
            mean_delay_hours = stats.get('mean', 0) / 3600
            delays.append({
                "from_activity": act1,
                "to_activity": act2,
                "mean_delay_hours": round(mean_delay_hours, 2)
            })

    # Sort to find maximum delay transition
    delays_sorted = sorted(delays, key=lambda x: x['mean_delay_hours'], reverse=True)
    
    return {
        "avg_total_case_duration_hours": round(avg_case_duration_hours, 2),
        "top_bottlenecks": delays_sorted
    }

# counterfactual optimisation engine
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"
)

def run_counterfactual_optimization(
    sop_text: str, 
    bottleneck_data: dict
) -> OptimizedProcessOutput:
    """
    Feeds PM4Py bottleneck evidence to LM Studio to generate a counterfactual,
    optimized workflow IR alongside simulated savings metrics.
    """
    prompt = f"""
    You are an expert BPM consultant and Process Optimization Agent.
    
    Current Operating Procedure:
    ---
    {sop_text}
    ---
    
    Real-World Performance Mining Data (PM4Py Analysis):
    - Average Total Case Duration: {bottleneck_data['avg_total_case_duration_hours']} hours
    - Measured Transition Delays: {bottleneck_data['top_bottlenecks']}
    
    Task:
    1. Identify the primary bottleneck from the performance data.
    2. Propose a counterfactual workflow modification to eliminate the delay (e.g., automate approvals, parallelize steps).
    3. Output an updated, optimized BPMN Intermediate Representation (IR) reflecting the fix.
    4. Provide estimated percentage improvements for time and cost.
    """

    completion = client.beta.chat.completions.parse(
        model="local-model",
        messages=[
            {"role": "system", "content": "Respond exclusively by conforming strictly to the requested JSON schema."},
            {"role": "user", "content": prompt}
        ],
        response_format=OptimizedProcessOutput,
        temperature=0.0
    )

    return completion.choices[0].message.parsed


if __name__ == "__main__":
    event_log_file = "dataset/event_log_holiday.csv"
    sop_file = "dataset/sop_holiday.txt"

    print("1. Mining Performance & Bottlenecks via PM4Py...")
    try:
        bottleneck_info = extract_process_bottlenecks(event_log_file)
        print(f"   -> Average Total Cycle Time: {bottleneck_info['avg_total_case_duration_hours']} hours")
        print(f"   -> Measured Delay Transitions: {bottleneck_info['top_bottlenecks']}")

        print("\n2. Reading Original SOP...")
        with open(sop_file, "r", encoding="utf-8") as f:
            sop_text = f.read()

        print("3. Generating Counterfactual Optimization via LM Studio...")
        optimized_result = run_counterfactual_optimization(sop_text, bottleneck_info)

        print("     Counterfactual optimizarion report   ")
        rec = optimized_result.recommendation
        print(f" Bottleneck Found:  {rec.bottleneck_identified}")
        print(f" Cause of Delay:     {rec.cause_of_delay}")
        print(f" Proposed Fix:       {rec.proposed_change}")
        print(f" Simulated Time Saved: {rec.estimated_time_saving_percent}%")
        print(f" Simulated Cost Saved: {rec.estimated_cost_saving_percent}%")

        print("\n4. Saving Optimized BPMN IR to 'dataset/optimized_ir.json'...")
        with open("dataset/optimized_ir.json", "w", encoding="utf-8") as f:
            f.write(optimized_result.optimized_process_ir.model_dump_json(indent=2))
            
        print("SUCCESS! Counterfactual optimization process complete.")

    except Exception as e:
        print(f"Execution Error: {e}")