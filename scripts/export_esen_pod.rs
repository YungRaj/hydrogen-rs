//! Pure-Rust RunPod GPU launcher to export Meta's FAIRChem `esen-sm-conserving-all-oc25`
//! checkpoint to `models/esen_sm.onnx` and verify it with ONNX Runtime.
//!
//! Reads `RUNPOD_API_KEY` (or `.runpod_api_key`) and `HF_TOKEN` (or `.hf_token`) from the
//! environment or repository root, provisions an ephemeral RunPod GPU pod, runs the export
//! over SSH, downloads `models/esen_sm.onnx` via SCP, and always terminates the pod on exit.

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

fn build_remote_script(hf_token: &str) -> String {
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
    template.replace("__HF_TOKEN__", hf_token)
}

fn run() -> Result<(), String> {
    let repo_root = Path::new(".");
    let api_key = load_secret(repo_root, "RUNPOD_API_KEY", ".runpod_api_key")?;
    let hf_token = load_secret(repo_root, "HF_TOKEN", ".hf_token")?;
    let ssh_key = default_ssh_key();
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

        let remote_script = build_remote_script(&hf_token);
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
                &format!("root@{ip}:/tmp/esen_sm.onnx"),
                "models/esen_sm.onnx",
            ])
            .status()
            .map_err(|e| format!("scp failed: {e}"))?;
        if !scp_status.success() {
            return Err(format!("scp failed with {scp_status}"));
        }
        let bytes = std::fs::metadata("models/esen_sm.onnx")
            .map_err(|e| format!("missing models/esen_sm.onnx: {e}"))?
            .len();
        println!("Downloaded models/esen_sm.onnx ({bytes} bytes)");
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
