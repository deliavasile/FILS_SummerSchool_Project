import json
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Literal

# ==========================================
# 1. DEFINE STRICT INTERMEDIATE SCHEMA (IR)
# ==========================================
class NodeIR(BaseModel):
    id: str = Field(description="Unique step ID, e.g., task_1, gateway_1")
    name: str = Field(description="Clear name of the activity or decision point")
    type: Literal["StartEvent", "EndEvent", "Task", "ExclusiveGateway", "ParallelGateway"] = Field(
        description="Node type conforming to BPMN standards"
    )
    role: str = Field(description="Department or role performing the step")

class EdgeIR(BaseModel):
    source_id: str = Field(description="ID of the source node where the flow starts")
    target_id: str = Field(description="ID of the target node where the flow ends")
    condition: str = Field(default="", description="Branching condition (only for exclusive gateways, e.g., 'Approved')")

class BPMNIntermediateRepresentation(BaseModel):
    process_name: str
    nodes: List[NodeIR]
    edges: List[EdgeIR]

# ==========================================
# 2. CONNECT TO LOCAL LM STUDIO SERVER
# ==========================================
client = OpenAI(
    base_url="http://localhost:1234/v1",  # LM Studio default endpoint
    api_key="lm-studio"                  # Generic API key
)

def extract_process_from_text(sop_text: str) -> BPMNIntermediateRepresentation:
    prompt = f"""
    You are a Business Process Management expert. 
    Analyze the operational procedure below and extract the process steps into a clear workflow structure.
    
    Procedure to analyze:
    ---
    {sop_text}
    ---
    """

    completion = client.beta.chat.completions.parse(
        model="local-model",
        messages=[
            {"role": "system", "content": "Respond exclusively by conforming strictly to the requested JSON schema."},
            {"role": "user", "content": prompt}
        ],
        response_format=BPMNIntermediateRepresentation,
        temperature=0.0
    )

    return completion.choices[0].message.parsed

# Local execution test
if __name__ == "__main__":
    try:
        # Reading updated filename: dataset/sop_holiday.txt (or sop_holiday.csv)
        with open("dataset/sop_holiday.txt", "r", encoding="utf-8") as f:
            sop_content = f.read()

        print("Sending SOP text to LM Studio...")
        result = extract_process_from_text(sop_content)
        print("\nExtracted Output (Validated JSON IR):")
        print(result.model_dump_json(indent=2))
        
    except FileNotFoundError:
        print("Error: Could not find 'dataset/sop_holiday.txt'. Please check your filename in the 'dataset/' directory.")
    except Exception as e:
        print(f"An error occurred while connecting to LM Studio: {e}")
        print("Make sure 'Start Server' is active inside LM Studio!")