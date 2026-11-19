"""Explicitly stamp the already recorded first run after adding cache checks.

This one-time migration is deliberately separate from the normal runner. It
requires the recorded successful full run and exact prespecified inputs/config.
"""

import json
import time

import numpy as np
import pandas as pd

import corrected_joint as joint


def main():
    here=joint.HERE
    commands=[json.loads(line) for line in (here/"executed_commands.jsonl").read_text().splitlines() if line.strip()]
    complete=[item for item in commands if item.get("stage")=="all" and item.get("exit_code")==0]
    assert complete, "The recorded original full run must have completed successfully"
    assert json.loads((here/"prespecified_config.json").read_text())==joint.SETTINGS
    metadata=json.loads((here/"fit_metadata.json").read_text())
    provenance=joint.experiment_provenance()
    assert metadata["source_sha256"]==provenance["source_sha256"]
    fits=pd.read_csv(here/"gp_fits.csv")
    assert len(fits)==48 and fits.optimizer_starts.eq(4).all()
    assert set(fits.stage)=={"outer","inner_oof"}
    _,_,_,_,train,test=joint.data()
    assert metadata["train_source_rows"]==train.tolist() and metadata["test_source_rows"]==test.tolist()
    expected=[here/f"evaluation_{prior}_{n}" for prior in joint.SETTINGS["priors"] for n in joint.SETTINGS["joint_grids"]]
    for directory in expected:
        config=json.loads((directory/"completed.json").read_text())
        assert config["status"]=="COMPLETE"
        frame=pd.read_csv(directory/"case_draw_results.csv",usecols=["case","strategy","noise_frac","draw"])
        assert len(frame)==157932 and len(frame.case.unique())==82
        assert not frame.duplicated(["case","strategy","noise_frac","draw"]).any()
    metadata["provenance"]=provenance
    joint.save_json(here/"fit_metadata.json",metadata)
    query_files=sorted(here.glob("queries_*.npz"))
    for path in query_files:
        with np.load(path) as cache:
            assert np.isfinite(cache["mu"]).all() and np.isfinite(cache["sd"]).all()
            assert (cache["sd"]>0).all()
        joint.query_provenance(path,write=True)
    for directory in expected:
        joint.evaluation_provenance(directory,write=True)
    report={"status":"COMPLETE","adoption_time_unix":time.time(),
            "reason":"First controlled full run began before provenance wrappers were added. Numerical methods, input bytes and prespecified config were unchanged; caches were adopted only after recorded successful completion and structural checks.",
            "launch_source_digest_available":False,
            "development_changes_during_first_run":[
                "Default data location changed to the portable folder containing byte-identical CSV inputs",
                "Source/config/dependency/file-hash cache reuse guards were added",
                "Explicit coarse/fine convergence CLI options and non-NaN endpoint comparison counts were added",
                "Prediction resume now checks both joint and known-loading query caches before returning"],
            "scope_of_attestation":"The new digest identifies the reviewed final source; it is not claimed to be a digest captured at the launch of the pre-guard run. The one-time migration and its numerical independent checks remain explicit.",
            "recorded_full_run":complete[-1],"experiment_fingerprint":provenance["fingerprint"],
            "query_caches":len(query_files),"completed_evaluations":[p.name for p in expected],
            "future_policy":"Normal runner refuses cache reuse when input/config/code/dependencies or cached file hashes differ, or when provenance is missing."}
    joint.save_json(here/"provenance_adoption.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
