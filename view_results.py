import pandas as pd
import pm4py

df = pd.read_csv("dataset/event_log_holiday.csv")
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df_renamed = df.rename(columns={
    'Case_ID': 'case:concept:name',
    'Activity': 'concept:name',
    'Timestamp': 'time:timestamp'
})
df_renamed['case:concept:name'] = df_renamed['case:concept:name'].astype(str)

event_log = pm4py.convert_to_event_log(df_renamed)
dfg, start_activities, end_activities = pm4py.discover_dfg(event_log)

pm4py.save_vis_dfg(dfg, start_activities, end_activities, "dataset/process_diagram.html")
print("The interactive diagram has been saved in 'dataset/process_diagram.html'. Open the file in your browser!")