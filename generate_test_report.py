import json
import os
import glob
from pathlib import Path

from report_generator.report_service import generate_classification_report

# Load the latest inspection result
files = glob.glob("outputs/inspection_results/*.json")
latest_file = max(files, key=os.path.getmtime)

with open(latest_file, "r", encoding="utf-8") as f:
    inspection_result = json.load(f)

# Get the original uploaded radiograph
original_image_path = inspection_result.get("original_image_path")

# Report metadata
report_metadata = {
    "project_name": "PipelineAI Weld Inspection",
    "pipeline_id": "PIPELINE-001",
    "weld_joint_id": "WELD-001"
}

# Generate report
result = generate_classification_report(
    inspection_result=inspection_result,
    report_metadata=report_metadata,
    original_image_path=original_image_path,
    output_dir="outputs/reports"
)

print("\nREPORT GENERATED:")
print(json.dumps(result, indent=4))