import kagglehub
import shutil
from pathlib import Path

source = Path(kagglehub.dataset_download("thedevastator/higher-education-predictors-of-student-retention"))
destination = Path("student-dataset")

destination.mkdir(parents=True, exist_ok=True)
shutil.copytree(source, destination, dirs_exist_ok=True)

print("Path to dataset files:", destination)