"""W7: remove v3/sealed/replay_w7/ (oracle-replay work files) bottom-up with os.unlink/os.rmdir (no file is opened). Counts only."""
import sys
sys.dont_write_bytecode = True
V3 = "/workspace/participant/halo-assay-investigator/assay_lab/v3"
sys.path.insert(0, V3)
import guard  # noqa: E402
guard.install()
import json, os  # noqa: E401,E402

D = V3 + "/sealed/replay_w7"
n_f = n_d = 0
with guard.sealed_access([D], "W7 seal step: remove replay work files (counts only)"):
    if os.path.isdir(D):
        for root, dirs, files in os.walk(D, topdown=False):
            for f in files:
                os.unlink(os.path.join(root, f)); n_f += 1
            for x in dirs:
                os.rmdir(os.path.join(root, x)); n_d += 1
        os.rmdir(D); n_d += 1
print(json.dumps({"files_removed": n_f, "dirs_removed": n_d, "exists_after": os.path.exists(D)}))
