extractor.py: Reads your written policy text and turns it into a structured, step-by-step list.

validator.py: Double-checks the list to make sure no steps are missing or broken, then calculates where to draw the boxes and arrows.

conformance.py: It compares the official flowchart steps against what employees actually did in the computer logs. It checks if people followed the right path or if they skipped steps and went off-script. It calculates the exact wait time between every single step.

optimizer.py: Finds the biggest bottleneck (delay), asks the AI for a smarter way to do it, and saves the new, faster process.