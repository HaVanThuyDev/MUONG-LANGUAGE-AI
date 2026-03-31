import subprocess, sys
subprocess.run([sys.executable, "model/train.py"])
print("✅ Retrain xong! Restart API để áp dụng.")