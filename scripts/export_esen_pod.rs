//! Pure-Rust GPU/SSH launcher to export Meta's FAIRChem `esen-md-direct-all-oc25`
//! checkpoint to `models/esen_sm.onnx` (or batched `models/esen_sm_batched.onnx` with `--batched`)
//! and verify parity with ONNX Runtime.
//!
//! Supports either an ephemeral RunPod GPU pod (default, requires `RUNPOD_API_KEY` and `HF_TOKEN`)
//! or an existing SSH host (`--ssh-host user@host --ssh-port 2222`, uses remote `~/.cache/huggingface/token`
//! if `HF_TOKEN` is unset and installs deps in user-space under `$HOME/hydrogen-work/deps/envs/export-env`).

use serde_json::Value;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
const MAX_COST_PER_HR: f64 = 0.60;

fn load_secret(repo_root: &Path, env_name: &str, file_name: &str) -> Result<String, String> {
    if let Ok(val) = std::env::var(env_name) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let path = repo_root.join(file_name);
    if path.is_file() {
        let content = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    Err(format!("Missing {env_name} (set env var or write {file_name})"))
}

fn default_ssh_key() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_owned());
    let ed = format!("{home}/.ssh/id_ed25519");
    if Path::new(&ed).is_file() {
        ed
    } else {
        format!("{home}/.ssh/id_rsa")
    }
}

fn gql(api_key: &str, query: &str) -> Result<Value, String> {
    let payload = serde_json::json!({ "query": query }).to_string();
    let url = format!("{GRAPHQL_URL}?api_key={api_key}");
    let out = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "-H",
            "User-Agent: hydrogen-rs/1.0",
            "-d",
            &payload,
            &url,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "RunPod GraphQL request failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid JSON from RunPod: {e}"))
}

fn terminate_pod(api_key: &str, pod_id: &str) {
    let query = format!(r#"mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}"#);
    match gql(api_key, &query) {
        Ok(_) => println!("Terminated pod {pod_id}"),
        Err(e) => eprintln!("Warning: failed to terminate pod {pod_id}: {e}"),
    }
}

fn build_remote_script(hf_token: Option<&str>, batched: bool, use_user_env: bool) -> String {
    let env_setup = if use_user_env {
        r#"export BIN_DIR="$HOME/hydrogen-work/bin"
export ENV_DIR="$HOME/hydrogen-work/deps/envs/export-env"
mkdir -p "$BIN_DIR" "$HOME/hydrogen-work/deps/envs"
export PATH="$BIN_DIR:$PATH"
if ! command -v micromamba >/dev/null 2>&1; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" --strip-components=1 bin/micromamba >/dev/null 2>&1
fi
if [ ! -x "$ENV_DIR/bin/python" ]; then
  echo "[export] Creating user-space export-env (python 3.11)..."
  micromamba create -y -p "$ENV_DIR" -c conda-forge python=3.11 pip >/dev/null 2>&1
fi
export PY="$ENV_DIR/bin/python"
"$PY" -c "import fairchem, onnx, onnxscript, onnxruntime, ase, huggingface_hub" >/dev/null 2>&1 || \
  "$ENV_DIR/bin/pip" install -q --no-cache-dir torch fairchem-core onnx onnxscript onnxruntime huggingface_hub ase"#
    } else {
        r#"export PY="python3"
pip install -q --no-cache-dir fairchem-core onnx onnxscript onnxruntime huggingface_hub ase"#
    };
    let hf_line = match hf_token {
        Some(t) => format!("export HF_TOKEN=\"{t}\""),
        None => "if [ -z \"${HF_TOKEN:-}\" ] && [ -f \"$HOME/.cache/huggingface/token\" ]; then export HF_TOKEN=\"$(cat \"$HOME/.cache/huggingface/token\")\"; fi".to_owned(),
    };
    if batched {
        let template = r#"set -euo pipefail
__HF_LINE__
__ENV_SETUP__
nice -n 10 "$PY" - <<'PY'
import os, torch, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper, TensorProto
from ase import Atom as AseAtom
from ase.build import fcc111
from huggingface_hub import login
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
from fairchem.core.calculate.pretrained_mlip import get_predict_unit
from fairchem.core.datasets.atomic_data import AtomicData

unit = get_predict_unit("esen-md-direct-all-oc25", device="cpu")
model = unit.model.module.eval()
cutoff = float(getattr(model.backbone, "cutoff", 6.0))
print(f"Loaded esen-md-direct-all-oc25, cutoff={cutoff}", flush=True)

def _ni_h():
    s = fcc111("Ni", size=(2, 2, 3), vacuum=12.0)
    top = s.positions[s.positions[:, 2].argmax()]
    s.append(AseAtom("H", position=[top[0], top[1], top[2] + 1.5]))
    return s

def _ni_pt():
    s = fcc111("Ni", size=(2, 2, 3), vacuum=12.0)
    syms = s.get_chemical_symbols()
    syms[-1] = "Pt"
    s.set_chemical_symbols(syms)
    return s

parity_cases = [
    ("Ni(111)", fcc111("Ni", size=(2, 2, 3), vacuum=12.0)),
    ("Pt(111)", fcc111("Pt", size=(2, 2, 3), vacuum=12.0)),
    ("Cu(111)", fcc111("Cu", size=(2, 2, 3), vacuum=12.0)),
    ("Pd(111)", fcc111("Pd", size=(2, 2, 3), vacuum=12.0)),
    ("Ni3Pt(111)", _ni_pt()),
    ("Ni(111)+H*", _ni_h()),
]
parity_refs = {}
for label, st in parity_cases:
    sd = AtomicData.from_ase(st, task_name="oc25", r_edges=False, r_data_keys=["spin", "charge"])
    po = unit.predict(sd)
    parity_refs[label] = (
        float(po["energy"].detach().cpu().reshape(-1)[0]),
        po["forces"].detach().cpu().numpy(),
    )

sample = AtomicData.from_ase(parity_cases[0][1], task_name="oc25", r_edges=False, r_data_keys=["spin", "charge"])
if hasattr(model, "_orig_mod"):
    model = model._orig_mod
AtomicData.validate = lambda self: None
if hasattr(model, "backbone") and hasattr(model.backbone, "otf_graph"):
    model.backbone.otf_graph = False
if hasattr(model, "backbone") and hasattr(model.backbone, "csd_embedding") and getattr(model.backbone, "use_dataset_embedding", False):
    with torch.no_grad():
        _oc25_emb = model.backbone.dataset_embedding(["oc25"]).detach().clone()
    model.backbone.register_buffer("_hydrogen_oc25_ds_emb", _oc25_emb)
    def _batched_csd(charge, spin, dataset):
        chg_emb = model.backbone.charge_embedding(charge)
        spin_emb = model.backbone.spin_embedding(spin)
        ds_emb = model.backbone._hydrogen_oc25_ds_emb.to(chg_emb.device).expand(chg_emb.shape[0], -1)
        return torch.nn.SiLU()(model.backbone.mix_csd(torch.cat((chg_emb, spin_emb, ds_emb), dim=1)))
    model.backbone.csd_embedding = _batched_csd
if hasattr(model, "backbone") and hasattr(model.backbone, "_generate_graph"):
    def _batched_generate_graph(data_dict):
        data_dict["gp_node_offset"] = 0
        edge_index = data_dict["edge_index"]
        edge_batch = data_dict["batch"][edge_index[1]]
        cell_per_edge = data_dict["cell"][edge_batch]
        shifts = torch.einsum(
            "ij,ijk->ik",
            data_dict["cell_offsets"].to(cell_per_edge.dtype),
            cell_per_edge,
        )
        edge_distance_vec = (
            data_dict["pos"][edge_index[0]]
            - data_dict["pos"][edge_index[1]]
            + shifts
        )
        edge_distance = torch.linalg.norm(edge_distance_vec, dim=-1, keepdim=False)
        return {
            "edge_index": edge_index,
            "edge_distance": edge_distance,
            "edge_distance_vec": edge_distance_vec,
        }
    model.backbone._generate_graph = _batched_generate_graph
if hasattr(model, "output_heads"):
    for _hname, _head in model.output_heads.items():
        if hasattr(_head, "energy_block") and getattr(getattr(_head, "regress_config", None), "direct_forces", True):
            def _make_batched_energy_fwd(hd):
                def _fwd(data, emb):
                    ekey = f"{hd.prefix}_energy" if hd.prefix else "energy"
                    scalar_emb = emb["node_embedding"][:, 0, :]
                    node_e = hd.energy_block(scalar_emb).view(-1)
                    e_sys = torch.zeros_like(data["natoms"], dtype=node_e.dtype).scatter_add(0, data["batch"], node_e)
                    if getattr(hd, "reduce", "sum") == "mean":
                        e_sys = e_sys / data["natoms"].to(node_e.dtype)
                    return {ekey: {"energy": e_sys} if getattr(hd, "wrap_property", True) else e_sys}
                return _fwd
            _head.forward = _make_batched_energy_fwd(_head)

e_task = unit.tasks["energy"]
er_sd = e_task.element_references.state_dict()
atom_refs_t = next(iter(er_sd.values())).detach().cpu().float().reshape(-1)
norm_sd = e_task.normalizer.state_dict()
norm_mean = float(norm_sd["mean"].reshape(-1)[0]) if "mean" in norm_sd else 0.0
norm_std = float(norm_sd["rmsd"].reshape(-1)[0]) if "rmsd" in norm_sd else 1.0
f_norm_std = 1.0
if "forces" in unit.tasks and getattr(unit.tasks["forces"], "normalizer", None) is not None:
    fn_sd = unit.tasks["forces"].normalizer.state_dict()
    if "rmsd" in fn_sd:
        f_norm_std = float(fn_sd["rmsd"].reshape(-1)[0])

SHIFTS = np.array([[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], dtype=np.float32)

def pack_batch(ase_list):
    zs, poss, cells, batches, natoms, src_all, dst_all, off_all, nedges = [], [], [], [], [], [], [], [], []
    atom_offset = 0
    for b_idx, st in enumerate(ase_list):
        z = np.asarray(st.get_atomic_numbers(), dtype=np.int64)
        pos = np.asarray(st.get_positions(), dtype=np.float32)
        cell = np.asarray(st.get_cell().array, dtype=np.float32)
        n = len(z)
        cart_shifts = SHIFTS @ cell  # [125, 3]
        diff = pos[None, :, None, :] + cart_shifts[None, None, :, :] - pos[:, None, None, :]
        dist2 = np.sum(diff * diff, axis=-1)
        ii, jj, ss = np.nonzero((dist2 > 1e-8) & (dist2 <= cutoff * cutoff))
        src_all.append(jj.astype(np.int64) + atom_offset)
        dst_all.append(ii.astype(np.int64) + atom_offset)
        off_all.append(SHIFTS[ss])
        nedges.append(len(ii))
        zs.append(z)
        poss.append(pos)
        cells.append(cell)
        batches.append(np.full(n, b_idx, dtype=np.int64))
        natoms.append(n)
        atom_offset += n
    return (
        torch.from_numpy(np.concatenate(zs)),
        torch.from_numpy(np.concatenate(poss, axis=0)),
        torch.from_numpy(np.stack(cells, axis=0)),
        torch.from_numpy(np.concatenate(batches)),
        torch.from_numpy(np.asarray(natoms, dtype=np.int64)),
        torch.from_numpy(np.stack([np.concatenate(src_all), np.concatenate(dst_all)], axis=0)),
        torch.from_numpy(np.concatenate(off_all, axis=0)),
        torch.from_numpy(np.asarray(nedges, dtype=np.int64)),
    )

class EsenBatchedOnnxWrapper(torch.nn.Module):
    def __init__(self, core_model, atom_refs_tensor, charge_val: int, spin_val: int):
        super().__init__()
        self.core = core_model
        self.charge_val = charge_val
        self.spin_val = spin_val
        self.register_buffer("atom_refs", atom_refs_tensor)

    def forward(self, atomic_numbers, positions, cell, batch, natoms, edge_index, cell_offsets, nedges):
        b = cell.shape[0]
        pbc = torch.ones((b, 3), dtype=torch.bool, device=positions.device)
        charge = torch.full((b,), self.charge_val, dtype=torch.long, device=positions.device)
        spin = torch.full((b,), self.spin_val, dtype=torch.long, device=positions.device)
        zeros_n = torch.zeros_like(atomic_numbers)
        data = AtomicData(
            pos=positions,
            atomic_numbers=atomic_numbers,
            cell=cell,
            pbc=pbc,
            natoms=natoms,
            edge_index=edge_index,
            cell_offsets=cell_offsets,
            nedges=nedges,
            batch=batch,
            charge=charge,
            spin=spin,
            fixed=zeros_n,
            tags=zeros_n,
            dataset=["oc25"],
        )
        out = self.core(data)
        e_val = out["energy"]["energy"] if isinstance(out["energy"], dict) else out["energy"]
        f_val = out["forces"]["forces"] if isinstance(out["forces"], dict) else out["forces"]
        energy = e_val.reshape(-1).float() * norm_std + norm_mean
        energy = energy.scatter_add(0, batch, self.atom_refs[atomic_numbers].float())
        forces = f_val.reshape(-1, 3).float() * f_norm_std
        return energy, forces

charge_v = int(sample.charge.reshape(-1)[0])
spin_v = int(sample.spin.reshape(-1)[0])
wrapper = EsenBatchedOnnxWrapper(model, atom_refs_t, charge_v, spin_v).eval()

# Export with B=3 mixed atom counts (12 + 12 + 13 = 37 atoms) so all batch dims stay dynamic
sample_inputs = pack_batch([parity_cases[0][1], parity_cases[1][1], parity_cases[5][1]])
with torch.no_grad():
    we, wf = wrapper(*sample_inputs)
print(f"Wrapper B=3 check: E={we.tolist()} refs=[{parity_refs['Ni(111)'][0]:.5f}, {parity_refs['Pt(111)'][0]:.5f}, {parity_refs['Ni(111)+H*'][0]:.5f}]", flush=True)

b_dim = torch.export.Dim("batch", min=1, max=512)
n_dim = torch.export.Dim("n_atoms", min=2, max=16384)
e_dim = torch.export.Dim("n_edges", min=2, max=131072)
ep = torch.export.export(
    wrapper,
    sample_inputs,
    dynamic_shapes=(
        {0: n_dim},
        {0: n_dim},
        {0: b_dim},
        {0: n_dim},
        {0: b_dim},
        {1: e_dim},
        {0: e_dim},
        {0: b_dim},
    ),
    strict=False,
)
out_path = "/tmp/esen_sm_batched.onnx"
torch.onnx.export(
    ep,
    sample_inputs,
    out_path,
    opset_version=18,
    input_names=["atomic_numbers", "positions", "cell", "batch", "natoms", "edge_index", "cell_offsets", "nedges"],
    output_names=["energy", "forces"],
    dynamo=True,
    optimize=False,
)
m = onnx.load(out_path, load_external_data=True)
import onnxscript
print(f"Optimizing ONNX graph ({len(m.graph.node)} nodes)...", flush=True)
m = onnxscript.optimizer.optimize(m)
print(f"Optimized ONNX graph -> {len(m.graph.node)} nodes", flush=True)
changed = 0
for init in m.graph.initializer:
    if init.data_type == TensorProto.DOUBLE:
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), name=init.name))
        changed += 1
for node in m.graph.node:
    if node.op_type == "Cast":
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                attr.i = TensorProto.FLOAT
                changed += 1
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.DOUBLE:
            attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float32), name=attr.t.name))
            changed += 1
for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    if vi.type.tensor_type.elem_type == TensorProto.DOUBLE:
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
print(f"Converted {changed} DOUBLE nodes/initializers -> FLOAT32", flush=True)
onnx.save_model(m, out_path, save_as_external_data=False)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
sess = ort.InferenceSession(out_path, sess_options=so, providers=["CPUExecutionProvider"])
names = ["atomic_numbers", "positions", "cell", "batch", "natoms", "edge_index", "cell_offsets", "nedges"]

# Verify B=1 and B=6 parity
for test_name, subset in [("B=1 Ni(111)", [parity_cases[0]]), ("B=6 all", parity_cases)]:
    packed = pack_batch([st for _, st in subset])
    feed = {k: v.numpy() for k, v in zip(names, packed)}
    oe, of = sess.run(None, feed)
    off = 0
    for idx, (label, st) in enumerate(subset):
        r_e, r_f = parity_refs[label]
        n = len(st)
        de = abs(float(oe[idx]) - r_e)
        df = float(np.abs(of[off:off+n] - r_f).max())
        off += n
        print(f"PARITY [{test_name}] {label:12s} | Ref={r_e:10.5f} | ORT={oe[idx]:10.5f} (|dE|={de:.2e}) | max|dF|={df:.2e}", flush=True)
        assert de < 0.15, f"Energy parity failed for {label}: |dE|={de}"
        assert df < 0.08, f"Force parity failed for {label}: max|dF|={df}"
PY
ls -lh /tmp/esen_sm_batched.onnx*
"#;
        return template
            .replace("__HF_LINE__", &hf_line)
            .replace("__ENV_SETUP__", env_setup);
    }
    let template = r#"set -euo pipefail
export HF_TOKEN="__HF_TOKEN__"
pip install -q --no-cache-dir fairchem-core onnx onnxscript onnxruntime huggingface_hub ase
python3 - <<'PY'
import os, torch, numpy as np
from ase.build import fcc111
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
from fairchem.core.calculate.pretrained_mlip import get_predict_unit
from fairchem.core.datasets.atomic_data import AtomicData

unit = get_predict_unit("esen-md-direct-all-oc25", device="cpu")
model = unit.model.module.eval()
cutoff = float(getattr(model.backbone, "cutoff", 6.0))
from ase import Atom as AseAtom
def _ni_h():
    s = fcc111("Ni", size=(2, 2, 3), vacuum=12.0)
    top = s.positions[s.positions[:, 2].argmax()]
    s.append(AseAtom("H", position=[top[0], top[1], top[2] + 1.5]))
    return s

def _ni_pt():
    s = fcc111("Ni", size=(2, 2, 3), vacuum=12.0)
    syms = s.get_chemical_symbols()
    syms[-1] = "Pt"
    s.set_chemical_symbols(syms)
    return s

atoms = fcc111("Ni", size=(2, 2, 3), vacuum=12.0)
parity_cases = [
    ("Ni(111)", atoms),
    ("Pt(111)", fcc111("Pt", size=(2, 2, 3), vacuum=12.0)),
    ("Cu(111)", fcc111("Cu", size=(2, 2, 3), vacuum=12.0)),
    ("Pd(111)", fcc111("Pd", size=(2, 2, 3), vacuum=12.0)),
    ("Ni3Pt(111)", _ni_pt()),
    ("Ni(111)+H*", _ni_h()),
]
parity_refs = {}
for label, st in parity_cases:
    sd = AtomicData.from_ase(st, task_name="oc25", r_edges=False, r_data_keys=["spin", "charge"])
    po = unit.predict(sd)
    parity_refs[label] = (
        float(po["energy"].detach().cpu().reshape(-1)[0]),
        po["forces"].detach().cpu().numpy(),
    )

sample = AtomicData.from_ase(atoms, task_name="oc25", r_edges=False, r_data_keys=["spin", "charge"])
ref_e, ref_f = parity_refs["Ni(111)"]
print("Ref energy:", ref_e, "forces shape:", ref_f.shape, flush=True)
if hasattr(model, "_orig_mod"):
    model = model._orig_mod
AtomicData.validate = lambda self: None

e_task = unit.tasks["energy"]
print("energy normalizer:", e_task.normalizer.state_dict(), flush=True)
er_sd = e_task.element_references.state_dict()
atom_refs_t = next(iter(er_sd.values())).detach().cpu().float().reshape(-1)
norm_sd = e_task.normalizer.state_dict()
norm_mean = float(norm_sd["mean"].reshape(-1)[0]) if "mean" in norm_sd else 0.0
norm_std = float(norm_sd["rmsd"].reshape(-1)[0]) if "rmsd" in norm_sd else 1.0

f_norm_std = 1.0
if "forces" in unit.tasks and getattr(unit.tasks["forces"], "normalizer", None) is not None:
    fn_sd = unit.tasks["forces"].normalizer.state_dict()
    print("forces normalizer:", fn_sd, flush=True)
    if "rmsd" in fn_sd:
        f_norm_std = float(fn_sd["rmsd"].reshape(-1)[0])

shifts = torch.tensor(
    [[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
    dtype=torch.float32,
)
if hasattr(model, "backbone") and hasattr(model.backbone, "otf_graph"):
    model.backbone.otf_graph = False
if hasattr(model, "backbone") and hasattr(model.backbone, "csd_embedding") and getattr(model.backbone, "use_dataset_embedding", False):
    with torch.no_grad():
        _oc25_emb = model.backbone.dataset_embedding(["oc25"]).detach().clone()
    model.backbone.register_buffer("_hydrogen_oc25_ds_emb", _oc25_emb)
    def _batched_csd(charge, spin, dataset):
        chg_emb = model.backbone.charge_embedding(charge)
        spin_emb = model.backbone.spin_embedding(spin)
        ds_emb = model.backbone._hydrogen_oc25_ds_emb.to(chg_emb.device).expand(chg_emb.shape[0], -1)
        return torch.nn.SiLU()(model.backbone.mix_csd(torch.cat((chg_emb, spin_emb, ds_emb), dim=1)))
    model.backbone.csd_embedding = _batched_csd
if hasattr(model, "backbone") and hasattr(model.backbone, "_generate_graph"):
    def _batched_generate_graph(data_dict):
        data_dict["gp_node_offset"] = 0
        edge_index = data_dict["edge_index"]
        edge_batch = data_dict["batch"][edge_index[1]]
        cell_per_edge = data_dict["cell"][edge_batch]
        shifts = torch.einsum(
            "ij,ijk->ik",
            data_dict["cell_offsets"].to(cell_per_edge.dtype),
            cell_per_edge,
        )
        edge_distance_vec = (
            data_dict["pos"][edge_index[0]]
            - data_dict["pos"][edge_index[1]]
            + shifts
        )
        edge_distance = torch.linalg.norm(edge_distance_vec, dim=-1, keepdim=False)
        return {
            "edge_index": edge_index,
            "edge_distance": edge_distance,
            "edge_distance_vec": edge_distance_vec,
        }
    model.backbone._generate_graph = _batched_generate_graph
if hasattr(model, "output_heads"):
    for _hname, _head in model.output_heads.items():
        if hasattr(_head, "energy_block") and getattr(getattr(_head, "regress_config", None), "direct_forces", True):
            def _make_batched_energy_fwd(hd):
                def _fwd(data, emb):
                    ekey = f"{hd.prefix}_energy" if hd.prefix else "energy"
                    scalar_emb = emb["node_embedding"][:, 0, :]
                    node_e = hd.energy_block(scalar_emb).view(-1)
                    e_sys = torch.zeros_like(data["natoms"], dtype=node_e.dtype).scatter_add(0, data["batch"], node_e)
                    if getattr(hd, "reduce", "sum") == "mean":
                        e_sys = e_sys / data["natoms"].to(node_e.dtype)
                    return {ekey: {"energy": e_sys} if getattr(hd, "wrap_property", True) else e_sys}
                return _fwd
            _head.forward = _make_batched_energy_fwd(_head)

class EsenOnnxWrapper(torch.nn.Module):
    def __init__(self, core_model, cutoff_r: float, atom_refs_tensor: torch.Tensor | None, charge_val: int, spin_val: int):
        super().__init__()
        self.core = core_model
        self.cutoff = cutoff_r
        self.register_buffer("shifts", shifts)
        self.register_buffer("pbc_true", torch.tensor([[True, True, True]], dtype=torch.bool))
        self.register_buffer("charge1", torch.tensor([charge_val], dtype=torch.long))
        self.register_buffer("spin1", torch.tensor([spin_val], dtype=torch.long))
        if atom_refs_tensor is not None:
            self.register_buffer("atom_refs", atom_refs_tensor)
        else:
            self.atom_refs = None

    def forward(self, atomic_numbers: torch.Tensor, positions: torch.Tensor, cell: torch.Tensor):
        n = atomic_numbers.shape[0]
        cart_shifts = self.shifts @ cell
        diff = positions.unsqueeze(0).unsqueeze(2) + cart_shifts.unsqueeze(0).unsqueeze(0) - positions.unsqueeze(1).unsqueeze(2)
        dist2 = (diff * diff).sum(dim=-1)
        mask = (dist2 > 1e-8) & (dist2 <= (self.cutoff * self.cutoff))
        idx = torch.nonzero(mask, as_tuple=False)
        torch._check(idx.shape[0] > 0)
        edge_index = torch.stack([idx[:, 1], idx[:, 0]], dim=0)
        cell_offsets = self.shifts[idx[:, 2]]
        zeros_n = torch.zeros_like(atomic_numbers)

        data = AtomicData(
            pos=positions,
            atomic_numbers=atomic_numbers,
            cell=cell.unsqueeze(0),
            pbc=self.pbc_true,
            natoms=n.reshape(1) if isinstance(n, torch.Tensor) else torch.tensor([n], dtype=torch.long),
            edge_index=edge_index,
            cell_offsets=cell_offsets,
            nedges=edge_index.shape[1].reshape(1) if isinstance(edge_index.shape[1], torch.Tensor) else torch.tensor([edge_index.shape[1]], dtype=torch.long),
            batch=zeros_n,
            charge=self.charge1,
            spin=self.spin1,
            fixed=zeros_n,
            tags=zeros_n,
            dataset=["oc25"],
        )
        out = self.core(data)
        e_val = out["energy"]["energy"] if isinstance(out["energy"], dict) else out["energy"]
        f_val = out["forces"]["forces"] if isinstance(out["forces"], dict) else out["forces"]
        energy = e_val.reshape(1) * norm_std + norm_mean
        if self.atom_refs is not None:
            energy = energy + self.atom_refs[atomic_numbers].sum().reshape(1)
        forces = f_val.reshape(n, 3) * f_norm_std
        return energy, forces

z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
pos = torch.tensor(atoms.get_positions(), dtype=torch.float32)
cell = torch.tensor(atoms.get_cell().array, dtype=torch.float32)

charge_v = int(sample.charge.reshape(-1)[0])
spin_v = int(sample.spin.reshape(-1)[0])
wrapper = EsenOnnxWrapper(model, cutoff, atom_refs_t, charge_v, spin_v).eval()
print("tasks:", list(unit.tasks.keys()), flush=True)
ce, cf = wrapper(z, pos, cell)
err = abs(float(ce.detach().cpu()[0]) - ref_e)
f_err = float(np.abs(cf.detach().cpu().numpy() - ref_f).max())
print(f"wrapper e={float(ce.detach().cpu()[0]):.6f} ref_e={ref_e:.6f} |dE|={err:.6e} max|dF|={f_err:.6e}", flush=True)
assert err < 0.05, f"Wrapper energy parity failed: |dE|={err}"
assert f_err < 0.05, f"Wrapper force parity failed: max|dF|={f_err}"

n_dim = torch.export.Dim("n_atoms", min=1, max=256)
ep = torch.export.export(wrapper, (z, pos, cell), dynamic_shapes=({0: n_dim}, {0: n_dim}, None), strict=False)
ep_e, ep_f = ep.module()(z, pos, cell)
print(f"ExportedProgram |dE|={abs(float(ep_e.detach().cpu()[0]) - ref_e):.6e} max|dF|={float(np.abs(ep_f.detach().cpu().numpy() - ref_f).max()):.6e}", flush=True)
torch.onnx.export(
    ep,
    (z, pos, cell),
    "/tmp/esen_sm.onnx",
    opset_version=18,
    input_names=["atomic_numbers", "positions", "cell"],
    output_names=["energy", "forces"],
    dynamo=True,
    optimize=False,
)
import onnx, onnxruntime as ort
m = onnx.load("/tmp/esen_sm.onnx", load_external_data=True)
onnx.save_model(m, "/tmp/esen_sm.onnx", save_as_external_data=False)
so = ort.SessionOptions()
so.intra_op_num_threads = 1
sess = ort.InferenceSession("/tmp/esen_sm.onnx", sess_options=so, providers=["CPUExecutionProvider"])

for label, st in parity_cases:
    r_e, r_f = parity_refs[label]
    sz = torch.tensor(st.get_atomic_numbers(), dtype=torch.long)
    sp = torch.tensor(st.get_positions(), dtype=torch.float32)
    sc = torch.tensor(st.get_cell().array, dtype=torch.float32)
    we, wf = wrapper(sz, sp, sc)
    w_err = abs(float(we.detach().cpu()[0]) - r_e)
    oe, of = sess.run(None, {"atomic_numbers": sz.detach().numpy(), "positions": sp.detach().numpy(), "cell": sc.detach().numpy()})
    ort_err = float(np.abs(oe[0] - r_e))
    ort_f_err = float(np.abs(of - r_f).max())
    print(f"PARITY {label:12s} | Ref={r_e:10.5f} | ORT={oe[0]:10.5f} (|dE|={ort_err:.2e}) | max|dF|={ort_f_err:.2e}", flush=True)
    assert w_err < 0.15, f"Wrapper parity failed for {label}: |dE|={w_err}"
    assert ort_err < 0.15, f"ORT parity failed for {label}: |dE|={ort_err}"
    assert ort_f_err < 0.08, f"ORT force parity failed for {label}: max|dF|={ort_f_err}"
PY
ls -lh /tmp/esen_sm.onnx*
"#;
    template.replace("__HF_TOKEN__", hf_token.unwrap_or_default())
}

fn run() -> Result<(), String> {
    let mut batched = false;
    let mut ssh_host: Option<String> = None;
    let mut ssh_port: u16 = 22;
    let mut ssh_key = default_ssh_key();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--batched" => batched = true,
            "--ssh-host" => ssh_host = args.next(),
            "--ssh-port" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<u16>().ok()) {
                    ssh_port = v;
                }
            }
            "--ssh-key" => {
                if let Some(v) = args.next() {
                    ssh_key = v;
                }
            }
            "--help" | "-h" => {
                println!("export_esen_pod [--batched] [--ssh-host USER@HOST] [--ssh-port PORT] [--ssh-key PATH]");
                return Ok(());
            }
            other => return Err(format!("unknown option: {other}")),
        }
    }

    let repo_root = Path::new(".");
    let (remote_file, local_file) = if batched {
        ("/tmp/esen_sm_batched.onnx", "models/esen_sm_batched.onnx")
    } else {
        ("/tmp/esen_sm.onnx", "models/esen_sm.onnx")
    };

    if let Some(host_spec) = ssh_host {
        let user_host = if host_spec.contains('@') {
            host_spec
        } else {
            format!("root@{host_spec}")
        };
        let hf_token = load_secret(repo_root, "HF_TOKEN", ".hf_token").ok();
        let remote_script = build_remote_script(hf_token.as_deref(), batched, !user_host.starts_with("root@"));
        println!("Running eSEN export (batched={batched}) on {user_host}:{ssh_port}...");
        let status = Command::new("ssh")
            .args([
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "BatchMode=yes",
                "-p", &ssh_port.to_string(),
                "-i", &ssh_key,
                &user_host,
                &remote_script,
            ])
            .status()
            .map_err(|e| format!("ssh failed: {e}"))?;
        if !status.success() {
            return Err(format!("Remote export failed with {status}"));
        }
        std::fs::create_dir_all("models").map_err(|e| format!("mkdir models failed: {e}"))?;
        let scp_status = Command::new("scp")
            .args([
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "BatchMode=yes",
                "-P", &ssh_port.to_string(),
                "-i", &ssh_key,
                &format!("{user_host}:{remote_file}"),
                local_file,
            ])
            .status()
            .map_err(|e| format!("scp failed: {e}"))?;
        if !scp_status.success() {
            return Err(format!("scp failed with {scp_status}"));
        }
        let bytes = std::fs::metadata(local_file).map(|m| m.len()).unwrap_or(0);
        println!("Downloaded {local_file} ({bytes} bytes)");
        return Ok(());
    }

    let api_key = load_secret(repo_root, "RUNPOD_API_KEY", ".runpod_api_key")?;
    let hf_token = load_secret(repo_root, "HF_TOKEN", ".hf_token")?;
    let pub_key = std::fs::read_to_string(format!("{ssh_key}.pub"))
        .map_err(|e| format!("failed to read {ssh_key}.pub: {e}"))?
        .trim()
        .to_owned();

    let types = gql(
        &api_key,
        "{ gpuTypes { id displayName memoryInGb lowestPrice(input: { gpuCount: 1 }) { uninterruptablePrice } } }",
    )?;
    let mut cands: Vec<(&str, &str, f64)> = types["data"]["gpuTypes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|g| {
            let mem = g["memoryInGb"].as_u64().unwrap_or(0);
            let price = g["lowestPrice"]["uninterruptablePrice"].as_f64()?;
            if mem >= 16 && price <= MAX_COST_PER_HR {
                Some((g["id"].as_str()?, g["displayName"].as_str()?, price))
            } else {
                None
            }
        })
        .collect();
    cands.sort_by(|a, b| a.2.total_cmp(&b.2));

    let mut pod_id: Option<String> = None;
    for (id, name, price) in cands.into_iter().take(5) {
        let mutation = format!(
            r#"mutation {{ podFindAndDeployOnDemand(input: {{ cloudType: ALL, gpuCount: 1, volumeInGb: 0, containerDiskInGb: 40, gpuTypeId: "{id}", name: "hydrogen-esen-export", imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04", ports: "22/tcp", supportPublicIp: true, startSsh: true, env: [{{ key: "PUBLIC_KEY", value: "{pub_key}" }}] }}) {{ id }} }}"#
        );
        if let Ok(res) = gql(&api_key, &mutation) {
            if let Some(pid) = res["data"]["podFindAndDeployOnDemand"]["id"].as_str() {
                println!("Deployed pod {pid} ({name} ${price:.2}/hr)");
                pod_id = Some(pid.to_owned());
                break;
            }
        }
    }
    let pod_id = pod_id.ok_or_else(|| "No RunPod GPU available".to_owned())?;

    let result = (|| -> Result<(), String> {
        let mut endpoint: Option<(String, u16)> = None;
        for _ in 0..60 {
            let q = format!(
                r#"{{ pod(input: {{ podId: "{pod_id}" }}) {{ runtime {{ ports {{ ip isIpPublic privatePort publicPort }} }} }} }}"#
            );
            if let Ok(info) = gql(&api_key, &q) {
                if let Some(ports) = info["data"]["pod"]["runtime"]["ports"].as_array() {
                    if let Some(p) = ports.iter().find(|p| {
                        p["privatePort"].as_u64() == Some(22) && p["isIpPublic"].as_bool() == Some(true)
                    }) {
                        if let (Some(ip), Some(port)) = (p["ip"].as_str(), p["publicPort"].as_u64()) {
                            let port = port as u16;
                            let ok = Command::new("ssh")
                                .args([
                                    "-o", "StrictHostKeyChecking=no",
                                    "-o", "UserKnownHostsFile=/dev/null",
                                    "-o", "ConnectTimeout=5",
                                    "-p", &port.to_string(),
                                    "-i", &ssh_key,
                                    &format!("root@{ip}"),
                                    "echo ok",
                                ])
                                .output()
                                .map(|o| o.status.success())
                                .unwrap_or(false);
                            if ok {
                                endpoint = Some((ip.to_owned(), port));
                                break;
                            }
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_secs(3));
        }
        let (ip, port) = endpoint.ok_or_else(|| "SSH timeout".to_owned())?;
        println!("Connected to {ip}:{port}");

        let remote_script = build_remote_script(Some(&hf_token), batched, false);
        let status = Command::new("ssh")
            .args([
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-p", &port.to_string(),
                "-i", &ssh_key,
                &format!("root@{ip}"),
                &remote_script,
            ])
            .status()
            .map_err(|e| format!("ssh failed: {e}"))?;
        if !status.success() {
            return Err(format!("Remote export failed with {status}"));
        }

        std::fs::create_dir_all("models")
            .map_err(|e| format!("failed to create models/: {e}"))?;
        let scp_status = Command::new("scp")
            .args([
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-P", &port.to_string(),
                "-i", &ssh_key,
                &format!("root@{ip}:{remote_file}"),
                local_file,
            ])
            .status()
            .map_err(|e| format!("scp failed: {e}"))?;
        if !scp_status.success() {
            return Err(format!("scp failed with {scp_status}"));
        }
        let bytes = std::fs::metadata(local_file)
            .map_err(|e| format!("missing {local_file}: {e}"))?
            .len();
        println!("Downloaded {local_file} ({bytes} bytes)");
        Ok(())
    })();

    terminate_pod(&api_key, &pod_id);
    result
}

fn main() {
    if let Err(e) = run() {
        eprintln!("export_esen_pod error: {e}");
        std::process::exit(1);
    }
}
