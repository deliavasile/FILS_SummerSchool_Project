1. Installation and Setup

Navigate to your project root folder in PowerShell or Terminal
Run the following command to install all necessary Python packages: 
	python -m pip install openai pydantic pm4py pandas numpy graphviz

2. How to run the pipeline

	Step 1: Start the Local LLM Server
Launch LM Studio.
Load Meta-Llama-3.1-8B-Instruct-Q4_K_M-GGUF
Navigate to the Local Server tab
Click Start Server

	Step 2: Run End-to-End Extraction & Optimization
Run: python optimizer.py

	Step 3: Run Baseline Comparisons	
Run: python baselines.py

	Step 4: Run the Experimental Suite
Run: python experiments.py

	Step 5: Visualize Process Diagrams
Run: python view_results.py
Go to the dataset folder and open process_diagram.html in browser

3. Overview of the files

extractor.py: Reads your written policy text and turns it into a structured, step-by-step list.

validator.py: Double-checks the list to make sure no steps are missing or broken, then calculates where to draw the boxes and arrows.

conformance.py: It compares the official flowchart steps against what employees actually did in the computer logs. It checks if people followed the right path or if they skipped steps and went off-script. It calculates the exact wait time between every single step.

optimizer.py: Finds the biggest bottleneck (delay), asks the AI for a smarter way to do it, and saves the new, faster process.

baselines.py: Runs tests against older or basic methods to prove that your program is faster and doesn't make silly mistakes.

experiments.py: Tests how well the program handles messy or missing data and measures how fast the AI runs.

view_results.py: Draws the process as a picture or web page so you can see the flowchart and numbers with your own eyes.

dataset/sop_holiday.txt: The written vacation rulebook you give the program to read.

dataset/event_log_holiday.csv: The history log showing real times and dates when employees actually requested and got approval for leave.

dataset/optimized_ir.json: The final file saved by the program containing the new, improved process with the bottleneck fixed.

This framework connects unstructured company policies with real-world execution data to optimize business operations:

-> Policy Translation: It uses a local AI to convert plain-text operating rules into a structured workflow diagram.

-> Process Auditing: It compares real system event logs against the workflow to verify compliance and measure exact delays between tasks.

-> Bottleneck Identification: It pinpoints major operational delays, such as long manual approval wait times.

-> Automated Redesign: It generates an optimized process model that removes bottlenecks, providing clear estimates of time and cost savings.
