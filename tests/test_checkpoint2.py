"""Numerical, statistical and integration regressions for the frozen benchmark."""

import json
import shutil
import tempfile
import uuid
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

from codex_project.elcon.config import CFG, MASTER_SEED, PAPER, configure
from codex_project.elcon.control import MAIN_METHODS, ORACLE_METHOD, pad_history, simulate_closed_loop
from codex_project.elcon.identify import FEATURE_NAMES, generate_identification_rollout, split_spec
from codex_project.elcon.io import digest, restore_verified, verified_zip, write_json
from codex_project.elcon.metrics import bandpower_xyz, holm, paired_statistics, summarize_control
from codex_project.elcon.models import SequenceDataset, fit_scalers, train_one
from codex_project.elcon.physics import (EA_NOM, MU_NOM, I_COM_NOM, allocate_tensions,
    cable_geometry, catenary_forces, command_to_rest_length, elastic_catenary_force,
    modal_force_correction, rigid_forward_about_O)
from codex_project.elcon.reference import inverse_reference_wrench, make_trajectory

torch.set_num_threads(1)


def test_wrench_and_length_jacobian_world():
    p = np.array([.3,-.1,2.0])
    R = Rotation.from_rotvec([.1,-.2,.15]).as_matrix()
    v, omega = np.array([.1,.2,-.3]), np.array([.2,-.2,.1])
    geo = cable_geometry(p,R,v,omega)
    h = 1e-6
    plus = cable_geometry(p+h*v,Rotation.from_rotvec(h*omega).as_matrix()@R)["L"]
    minus = cable_geometry(p-h*v,Rotation.from_rotvec(-h*omega).as_matrix()@R)["L"]
    np.testing.assert_allclose((plus-minus)/(2*h), geo["dL"], atol=2e-9)
    np.testing.assert_allclose(geo["dL"],-geo["W"].T@np.r_[v,omega])
    assert np.linalg.matrix_rank(geo["W"]) == 6
    assert np.linalg.det(R) == pytest.approx(1.)
    assert np.linalg.eigvalsh(I_COM_NOM).min() > 0


def test_rigid_inverse_forward_about_offset_origin():
    reference = make_trajectory(101,80,.01)
    k = 37
    a, alpha = rigid_forward_about_O(reference["R"][k],reference["omega"][k],
                                    inverse_reference_wrench(reference,k))
    np.testing.assert_allclose(a,reference["a"][k],atol=1e-12)
    np.testing.assert_allclose(alpha,reference["alpha"][k],atol=1e-12)


def test_catenary_endpoint_residual_and_zero_mode():
    geo = cable_geometry(np.array([1.,-.4,2.1]),np.eye(3))
    l0 = command_to_rest_length(geo,np.full(8,400.))
    for lengths in (l0,geo["L"]*1.025):
        forces,diag = catenary_forces(geo,lengths)
        assert diag["success"] and diag["max_resid"] < 1e-5
        assert (diag["T_upper"] >= diag["T_min_along"]).all()
        dF, slope = modal_force_correction(geo,forces,np.zeros((8,8,3)),EA_NOM,lengths)
        np.testing.assert_allclose(dF,0,atol=1e-10)
        np.testing.assert_array_equal(slope,0)
    force,diag = elastic_catenary_force([0,0,0],[0,0,4],3.99,EA_NOM,MU_NOM)
    assert diag["success"] and force[2] > 0
    assert diag["T_upper"]-diag["T_lower"] == pytest.approx(MU_NOM*9.81*3.99)
    assert not elastic_catenary_force([0,0,0],[0,0,4],4.01,EA_NOM,MU_NOM)[1]["success"]


def test_qp_box_kkt():
    W = cable_geometry(np.array([0.,0.,2.]),np.eye(3))["W"]
    h = np.array([900.,900.,1500.,0.,0.,900.])
    prev = np.full(8,350.)
    T, status = allocate_tensions(W,h,prev,150.,900.)
    assert status["success"] and np.all((150 <= T) & (T <= 900))
    scale = 79*9.81
    g = W.T@(W@T-h)/scale**2 + (.02*(T-400.)+.05*(T-prev))/1e6
    np.testing.assert_allclose(g[(T>150+1e-4)&(T<900-1e-4)],0,atol=1e-7)
    assert (g[T<150+1e-4]>=-1e-7).all()
    assert (g[T>900-1e-4]<=1e-7).all()
    assert status["normalized_wrench_residual"] == pytest.approx(np.linalg.norm(W@T-h)/scale)


def test_temporal_window_causal_trajectory_isolation_and_train_scaling():
    steps = 40
    bundle = dict(traj_len=steps,n_traj=2,
        features=np.broadcast_to(np.arange(80)[:,None,None],(80,8,len(FEATURE_NAMES))).copy(),
        ywrench=np.zeros((80,6)),ylocal=np.zeros((80,8,3)))
    scalers = fit_scalers(bundle)
    test = {**bundle,"features":bundle["features"]+1_000_000}
    ds = SequenceDataset(test,scalers)
    assert ds.indices.tolist() == list(range(24,40,2))+list(range(64,80,2))
    x,_ = ds[8]
    np.testing.assert_allclose(x[:,0,0]*scalers["feat_std"][0]+scalers["feat_mean"][0],
                               np.arange(40,65)+1_000_000,atol=.07,rtol=0)
    np.testing.assert_array_equal(ds.offsets,np.arange(-24,1))
    assert scalers["feat_mean"][0] == 39.5
    assert pad_history([np.array([1])],np.array([2]),3).ravel().tolist() == [1,1,2]
    assert "ea_scale" not in FEATURE_NAMES and "zeta" not in FEATURE_NAMES


def test_seed_separation_and_frozen_counts():
    configure("PAPER")
    assert PAPER["history"]==25 and PAPER["history_stride"]==1
    assert PAPER["dt"]==.01 and PAPER["controller_dt"]==.02
    assert len(MAIN_METHODS)*6*PAPER["control_trials"] == 600
    blocks = [set(range(MASTER_SEED+1000+i*100000,MASTER_SEED+1000+i*100000+max(n+8,4*n)+17))
              for i,(_,n,*_) in enumerate(split_spec())]
    blocks += [set(range(MASTER_SEED+s,MASTER_SEED+s+17)) for s in [300000,410000,450000,700000,900000,930000,960000]]
    assert len(set.union(*blocks)) == sum(map(len,blocks))


def test_residual_decomposition_and_dynamic_only_target():
    episode = generate_identification_rollout(20262031,"train",30,.01,"multisine","interior")
    np.testing.assert_allclose(episode["ywrench_total"],episode["ywrench_dynamic"]+episode["ywrench_param"],
                               rtol=1e-6,atol=3e-5)
    np.testing.assert_array_equal(episode["ywrench"],episode["ywrench_dynamic"])
    assert episode["features"].shape == (30,8,16)


def test_controller_clock_matched_noise_and_startup():
    logs, traces = [], []
    for method in MAIN_METHODS:
        raw = []
        logs.append(simulate_closed_loop(method,"mixed_disturbance",20261038,
                    dob_cutoff_hz=1.,composite_cutoff_hz=2.5,control_seconds=.08,warmup_seconds=.04,
                    infer=lambda window,seed: np.zeros(6),raw=raw))
        traces.append(raw)
        assert len(raw) == 12 and sum(row["controller_update"] for row in raw) == 6
        assert all(np.all((row["T_command"]>=150)&(row["T_command"]<=1500)) for row in raw)
    assert all(frame.episode_completed.iloc[0] for frame in logs)
    for raw in traces:
        # One plant-step measurement delay is common to all mixed trials.
        noise = np.stack([row["p_measured"]-raw[max(i-1,0)]["p"] for i,row in enumerate(raw)])
        base = traces[0]
        expected = np.stack([row["p_measured"]-base[max(i-1,0)]["p"] for i,row in enumerate(base)])
        np.testing.assert_allclose(noise,expected,atol=1e-15)


def test_online_history_replays_from_contiguous_plant_samples():
    raw = []

    def infer(window, seed):
        return np.r_[window[-1,0,:3]-window[0,0,:3],window[-2,1,3:6]]

    simulate_closed_loop("residual_qp","nominal",20261038,control_seconds=.32,warmup_seconds=.04,
                         infer=infer,raw=raw)
    features = [row["model_feature"] for row in raw]
    for k,row in enumerate(raw):
        if row["controller_update"]:
            window = pad_history(features[max(k-24,0):k],features[k],25)
            np.testing.assert_array_equal(row["raw_gru"],infer(window,11))


def test_transition_window_failure_penalty_and_psd():
    n=800
    t=np.arange(1,n+1)*.01
    g = simulate_closed_loop("catenary_qp","transition_chirp",20261038,control_seconds=.06,warmup_seconds=.02)
    frame = pd.concat([g.iloc[[0]]]*n,ignore_index=True)
    frame["step"] = np.arange(n)
    frame["time_s"] = t
    frame["pos_error"] = np.where(t<4.,2.,1.)
    frame["ex"] = np.sin(2*np.pi*4*t)
    frame[["ey","ez"]] = 0.
    row = summarize_control(frame,expected=n)
    assert row["primary_pos_rmse"] == 1.
    assert row["pos_rmse"] == pytest.approx(np.sqrt((399*4+401)/800))
    assert .3 < bandpower_xyz(frame,(2.5,5.5)) < .6
    sentinel = g.iloc[[0]].assign(step=-1,episode_completed=0,completion_fraction=0.,pos_error=5.)
    result = summarize_control(sentinel,expected=n)
    assert result["failure_aware_pos_rmse"] == 5.
    assert result["missing_steps"] == n and np.isnan(result["primary_pos_rmse"])


def test_paired_relative_means_and_holm():
    rows=[]
    for trial,(base,prop) in enumerate([(1.,.5),(3.,3.)]):
        for method,value in [("dob_qp",base),(MAIN_METHODS[-1],prop)]:
            rows.append(dict(scenario="nominal",method=method,trial=trial,episode_completed=1,
                             primary_pos_rmse=value,failure_aware_pos_rmse=value))
    table,pairs=paired_statistics(pd.DataFrame(rows),comparators=["dob_qp"],scenarios=["nominal"])
    assert table.mean_relative_improvement_pct.tolist()==[25.,25.]
    assert pairs.difference_m.tolist()==[.5,0.,.5,0.]
    np.testing.assert_allclose(holm([.03,.01,.04,np.nan]),[.09,.04,.09,1.])


@pytest.fixture
def artifact_dir():
    parent = Path(tempfile.gettempdir()).resolve()
    path = parent/f"elcon-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == parent
        shutil.rmtree(path)


def test_epoch_checkpoint_resume_matches_uninterrupted(artifact_dir, monkeypatch):
    rng = np.random.default_rng(17)
    bundle = dict(traj_len=35,n_traj=1,features=rng.normal(size=(35,8,16)),
                  ywrench=rng.normal(size=(35,6)),ylocal=rng.normal(size=(35,8,3)))
    ds = SequenceDataset(bundle,fit_scalers(bundle))
    monkeypatch.setitem(CFG,"max_epochs",1)
    monkeypatch.setitem(CFG,"batch_size",3)
    cpu = torch.device("cpu")
    train_one("global_gru",11,ds,ds,artifact_dir/"resumed",cpu)
    monkeypatch.setitem(CFG,"max_epochs",2)
    resumed, histories, _ = train_one("global_gru",11,ds,ds,artifact_dir/"resumed",cpu)
    direct, expected, _ = train_one("global_gru",11,ds,ds,artifact_dir/"direct",cpu)
    assert histories == expected
    for key,param in resumed.state_dict().items():
        torch.testing.assert_close(param,direct.state_dict()[key],rtol=0,atol=0)


def test_archive_hashes_and_required_files(artifact_dir):
    tmp_path = artifact_dir
    root=tmp_path/"root"
    root.mkdir()
    payload=root/"output.txt"
    payload.write_text("evidence",encoding="utf-8")
    result=verified_zip(root,tmp_path/"artifact.zip",{"output.txt"})
    with zipfile.ZipFile(result) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("sha256.json")) == {"output.txt":digest(payload)}
    with pytest.raises(RuntimeError,match="Missing required"):
        verified_zip(root,tmp_path/"bad.zip",{"missing"})



def test_truth_oracle_isolated_and_matches_accepted_plant_residual(monkeypatch):
    import codex_project.elcon.control as control
    original = control.oracle_residual
    calls = []
    def spy(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(control,"oracle_residual",spy)
    with pytest.raises(ValueError,match="Unknown controller"):
        simulate_closed_loop(ORACLE_METHOD,"mixed_disturbance",20261038)
    simulate_closed_loop("residual_qp","mixed_disturbance",20261038,
                         control_seconds=.08,warmup_seconds=.04,infer=lambda *_: np.zeros(6))
    assert not calls
    raw = []
    frame = simulate_closed_loop(ORACLE_METHOD,"mixed_disturbance",20261038,
                                  control_seconds=.08,warmup_seconds=.04,diagnostic=True,raw=raw)
    assert frame.episode_completed.iloc[0] and len(calls)>6
    for step in raw:
        if step["controller_update"]:
            np.testing.assert_allclose(step["oracle_uncapped"],step["true_dynamic"],atol=1e-6)
            assert np.all((step["T_command"]>=150)&(step["T_command"]<=1500))
        assert "model_feature" not in step


def test_recovery_and_result_layout_verify_bytes(artifact_dir):
    root = artifact_dir/"root"
    write_json(root/"run_identity.json",{"run_id":"test"})
    write_json(root/"status.json",{"status":"paused"})
    write_json(root/"resume"/"checkpoint.json",{"epoch":2})
    snapshot = verified_zip(root,artifact_dir/"snapshot.zip",{"run_identity.json"},include_resume=True)
    resumed = restore_verified(snapshot,artifact_dir/"resumed")
    assert digest(resumed/"resume"/"checkpoint.json")==digest(root/"resume"/"checkpoint.json")
    archive = verified_zip(root,artifact_dir/"result.zip",{"run_identity.json"},
                           name_for=lambda name:"01_Configurations/"+name)
    result = restore_verified(archive,artifact_dir/"result",categorized=True)
    assert digest(result/"status.json")==digest(root/"status.json")
    assert not (result/"resume").exists()

    corrupt = artifact_dir/"corrupt.zip"
    with zipfile.ZipFile(snapshot) as old, zipfile.ZipFile(corrupt,"w") as bad:
        for name in old.namelist():
            bad.writestr(name,b"{}" if name=="status.json" else old.read(name))
    destination = artifact_dir/"corrupt"
    with pytest.raises(RuntimeError,match="SHA-256 mismatch"):
        restore_verified(corrupt,destination)
    assert not destination.exists()


def test_reported_mean_of_ratios_differs_from_ratio_of_means():
    rows = []
    for trial,(b,p) in enumerate([(1.,.5),(3.,3.)]):
        for method,value in [("dob_qp",b),(MAIN_METHODS[-1],p)]:
            rows.append(dict(scenario="nominal",method=method,trial=trial,episode_completed=1,
                primary_pos_rmse=value,failure_aware_pos_rmse=value))
    summary,_=paired_statistics(pd.DataFrame(rows),comparators=["dob_qp"],scenarios=["nominal"])
    assert summary.mean_relative_improvement_pct.tolist()==[25.,25.]
    assert summary.ratio_of_matched_means_improvement_pct.tolist()==[12.5,12.5]


def test_dual_gpu_gru_validation(artifact_dir, monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    rng = np.random.default_rng(17)
    bundle = dict(traj_len=35, n_traj=1, features=rng.normal(size=(35,8,16)),
                  ywrench=rng.normal(size=(35,6)), ylocal=rng.normal(size=(35,8,3)))
    dataset = SequenceDataset(bundle,fit_scalers(bundle))
    monkeypatch.setitem(CFG,"max_epochs",1)
    monkeypatch.setitem(CFG,"batch_size",4)
    monkeypatch.setitem(CFG,"use_multi_gpu",True)
    seen = set()

    def record_validation_device(module, inputs):
        if not module.training:
            seen.add(inputs[0].device.index)

    import codex_project.elcon.models as models
    new_model = models.new_model

    def with_hook(kind):
        model = new_model(kind)
        model.register_forward_pre_hook(record_validation_device)
        return model

    monkeypatch.setattr(models,"new_model",with_hook)
    _, history, _ = train_one("global_gru",11,dataset,dataset,artifact_dir,torch.device("cuda"))
    assert {0,1} <= seen
    assert np.isfinite(history[0]["val_loss"])
