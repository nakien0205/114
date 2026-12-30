"""Run the VMS fire-warning demo (plain YOLO26n-P2 + flicker gate) from a source checkout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fire_warning.vms_demo import main
if __name__ == "__main__":
    main()
