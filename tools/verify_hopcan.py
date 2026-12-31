"""Compare SDK inference with Hopcan's held-out recorded torques, without acquiring data.

Run with the SDK's identification and simulation extras and the explicit local
checkout of hopcan/Parameter-Identification. No motor connection and no training are performed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

from reBotArm_control_py.actuator import load_cfg
from reBotArm_control_py.dynamics import MotionDynamics
from reBotArm_control_py.kinematics import load_robot_model
from reBotArm_control_py.simulation.benchmark import Fit


def verify(root, variant, preprocessing):
    directory = root / "Dynamic-Parameter-Identification" / "result"
    report = json.loads((directory / f"ident_{variant}_real/{variant}_real_report.json").read_text())
    path = directory / f"hardware_{variant}/{variant}_val_real_records.csv"
    data = preprocessing.preprocess_dataset(
        preprocessing.load_raw_dataset(path), vel_mode=report["vel_mode"],
        filter_cutoff=report["filter_cutoff_hz"], filter_order=4, trim_edges=report["trim_edges"],
        resample_uniform=True)
    fit = Fit.hopcan(root, variant)
    m = load_robot_model(load_cfg(f"rebotarm_{variant}.yaml")["urdf_path"])
    models = dict(nominal=MotionDynamics(m), urdf=MotionDynamics(m, fit.urdf),
                  two_stage=MotionDynamics(m, fit.urdf, fit.npz))
    states = list(zip(data["qpos"], data["qvel"], data["qacc"]))
    out = dict(validation_file=path.name, csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               samples=len(states), torque_source=data["torque_source"],
               quality=report["data_sufficiency"]["grade"])
    predictions = {}
    for name, model in models.items():
        tau = np.array([model.torque(q, q, v, a) for q, v, a in states])
        predictions[name] = tau
        residual = data["tau"] - tau
        out[name] = dict(rmse_nm=float(np.sqrt(np.mean(residual**2))),
                         joint_rmse_nm=np.sqrt(np.mean(residual**2, axis=0)).tolist(),
                         clipped=int((abs(tau) >= model.limits).sum()))
    # Direct reduced regressor evaluation is independent of the SDK's RNEA.
    with np.load(fit.npz, allow_pickle=False) as archive:
        values = dict(archive)
    idx = values["static_idx_g"]
    idx = 10 * (idx // 4) + idx % 4
    model = models["nominal"].model
    scratch, zeros = model.createData(), np.zeros(6)
    values_per_frame = []
    for q, v, a in states:
        y = pin.computeJointTorqueRegressor(model, scratch, q, v, a).copy()
        g = pin.computeJointTorqueRegressor(model, scratch, q, zeros, zeros)
        direct = (g[:, idx] @ values["static_pi_g"] + values["static_offset"]
                  + (y-g)[:, values["base_cols"]] @ values["beta_inertial"]
                  + values["fv"] * v + values["fc"] * np.tanh(v / values["coulomb_v0"]) + values["bias"])
        values_per_frame.append(direct)
    direct = np.array(values_per_frame)
    expected = report["val_metrics"]["per_joint"]
    reference = [expected[f"joint{i}"]["rmse_nm"] for i in range(1, 7)]
    out["max_regressor_error_nm"] = float(np.max(np.abs(direct - predictions["two_stage"])))
    out["max_report_rmse_delta_nm"] = float(np.max(np.abs(np.sqrt(np.mean((data["tau"] - direct)**2, axis=0))
                                                       - reference)))
    if out["max_regressor_error_nm"] > 1.e-8 or out["max_report_rmse_delta_nm"] > 1.e-7:
        raise ValueError(f"Hopcan validation discrepancy: {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopcan-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601/validation.json"))
    args = parser.parse_args()
    script = args.hopcan_dir / "Dynamic-Parameter-Identification/src/identify_dynamics.py"
    spec = importlib.util.spec_from_file_location("hopcan_preprocessing", script.resolve(strict=True))
    preprocessing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocessing)
    results = {v: verify(args.hopcan_dir, v, preprocessing) for v in ("rs", "dm")}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for v, item in results.items():
        print(v, item["samples"], "frames, RMSE in N m",
              *(round(item[name]["rmse_nm"], 5) for name in ("nominal", "urdf", "two_stage")),
              "max difference to reduced regressor", item["max_regressor_error_nm"])


if __name__ == "__main__":
    main()
