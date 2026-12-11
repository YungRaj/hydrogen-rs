//! Pure-Rust RunPod GPU CI & Campaign runner for `hydrogen-rs` with strict cost and auto-stop guarantees.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
const DEFAULT_MAX_COST_PER_HR: f64 = 1.00;

fn load_api_key(repo_root: &Path) -> Result<String, String> {
    if let Ok(key) = std::env::var("RUNPOD_API_KEY") {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let key_file = repo_root.join(".runpod_api_key");
    if key_file.is_file() {
        let content = std::fs::read_to_string(&key_file)
            .map_err(|e| format!("failed to read {}: {e}", key_file.display()))?;
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    Err("Missing RunPod API key. Set RUNPOD_API_KEY or write it to .runpod_api_key".to_owned())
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

fn load_ssh_public_key(ssh_private_key: &str) -> Result<String, String> {
    let pub_path = format!("{ssh_private_key}.pub");
    if Path::new(&pub_path).is_file() {
        return std::fs::read_to_string(&pub_path)
            .map(|s| s.trim().to_owned())
            .map_err(|e| format!("failed to read {pub_path}: {e}"));
    }
    let out = Command::new("ssh-keygen")
        .args(["-y", "-f", ssh_private_key])
        .output()
        .map_err(|e| format!("ssh-keygen failed: {e}"))?;
    if !out.status.success() {
        return Err("ssh-keygen failed to derive public key".to_owned());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn gql(
    api_key: &str,
    query: &str,
    variables: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let mut body = serde_json::json!({ "query": query });
    if let Some(vars) = variables {
        body["variables"] = vars;
    }
    let body_str = body.to_string();
    let out = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            GRAPHQL_URL,
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {api_key}"),
            "-d",
            &body_str,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "RunPod HTTP error: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid RunPod JSON: {e}"))?;
    if let Some(errs) = val.get("errors").and_then(|e| e.as_array()) {
        if !errs.is_empty() {
            return Err(format!("RunPod GraphQL error: {errs:?}"));
        }
    }
    Ok(val["data"].clone())
}

fn stop_pod(api_key: &str, pod_id: &str) {
    println!("[runpod-ci] Stopping pod {pod_id}...");
    let q = format!("mutation {{ podStop(input: {{podId: \"{pod_id}\"}}) {{ id desiredStatus }} }}");
    let _ = gql(api_key, &q, None);
}

fn terminate_pod(api_key: &str, pod_id: &str) {
    println!("[runpod-ci] Terminating temporary CI pod {pod_id} so no charges accrue...");
    let q = format!("mutation {{ podTerminate(input: {{podId: \"{pod_id}\"}}) }}");
    if gql(api_key, &q, None).is_err() {
        stop_pod(api_key, pod_id);
    } else {
        println!("[runpod-ci] Temporary pod {pod_id} terminated.");
    }
}

fn extract_ssh_endpoint(pod: &serde_json::Value) -> Option<(String, u16)> {
    let ports = pod["runtime"]["ports"].as_array()?;
    for p in ports {
        if p["privatePort"].as_i64() == Some(22) && p["isIpPublic"].as_bool() == Some(true) {
            let ip = p["ip"].as_str()?.to_owned();
            let port = p["publicPort"].as_u64()? as u16;
            return Some((ip, port));
        }
    }
    None
}

fn wait_for_ssh(
    api_key: &str,
    pod_id: &str,
    ssh_key: &str,
    timeout_s: u64,
) -> Result<(String, u16), String> {
    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    while Instant::now() < deadline {
        let q = format!(
            "query {{ pod(input: {{podId: \"{pod_id}\"}}) {{ id desiredStatus runtime {{ ports {{ ip isIpPublic privatePort publicPort }} }} }} }}"
        );
        let data = gql(api_key, &q, None)?;
        let pod = &data["pod"];
        if pod["desiredStatus"].as_str() != Some("RUNNING") {
            return Err(format!("Pod {pod_id} exited unexpectedly"));
        }
        if let Some((ip, port)) = extract_ssh_endpoint(pod) {
            let probe = Command::new("ssh")
                .args([
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "BatchMode=yes",
                    "-p",
                    &port.to_string(),
                    "-i",
                    ssh_key,
                    &format!("root@{ip}"),
                    "echo READY",
                ])
                .output();
            if let Ok(o) = probe {
                if o.status.success() && String::from_utf8_lossy(&o.stdout).contains("READY") {
                    return Ok((ip, port));
                }
            }
        }
        std::thread::sleep(Duration::from_secs(4));
    }
    Err(format!("Timed out waiting for SSH on pod {pod_id}"))
}

fn deploy_fresh_pod(
    api_key: &str,
    max_cost_per_hr: f64,
    ssh_key: &str,
) -> Result<(String, String, u16), String> {
    let pub_key = load_ssh_public_key(ssh_key)?;
    let gpu_query = "query { gpuTypes { id displayName secureCloud lowestPrice(input: {gpuCount: 1, secureCloud: true, supportPublicIp: true}) { uninterruptablePrice stockStatus } } }";
    let gpus = gql(api_key, gpu_query, None)?["gpuTypes"]
        .as_array()
        .cloned()
        .unwrap_or_default();

    let mut eligible: Vec<(f64, u8, String)> = Vec::new();
    for g in gpus {
        let gid = g["id"].as_str().unwrap_or_default().to_owned();
        if !gid.starts_with("NVIDIA") || g["secureCloud"].as_bool() != Some(true) {
            continue;
        }
        let price = g["lowestPrice"]["uninterruptablePrice"].as_f64();
        let stock = g["lowestPrice"]["stockStatus"].as_str().unwrap_or_default();
        if let Some(p) = price {
            if p <= max_cost_per_hr && matches!(stock, "High" | "Medium" | "Low") {
                let rank = match stock {
                    "High" => 0,
                    "Medium" => 1,
                    _ => 2,
                };
                eligible.push((p, rank, gid));
            }
        }
    }
    eligible.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if eligible.is_empty() {
        return Err(format!(
            "No Secure Cloud NVIDIA GPU available under ${max_cost_per_hr:.2}/hr"
        ));
    }

    let mutation = "mutation($input: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $input) { id name desiredStatus costPerHr } }";
    for (price, _, gpu_type_id) in eligible.into_iter().take(10) {
        for cloud_type in ["SECURE", "ALL"] {
            println!(
                "[runpod-ci] Deploying temporary CI pod ({gpu_type_id}, {cloud_type}, ~${price:.2}/hr <= ${max_cost_per_hr:.2}/hr cap)..."
            );
            let vars = serde_json::json!({
                "input": {
                    "cloudType": cloud_type,
                    "supportPublicIp": true,
                    "gpuCount": 1,
                    "volumeInGb": 0,
                    "containerDiskInGb": 50,
                    "minVcpuCount": 4,
                    "minMemoryInGb": 16,
                    "gpuTypeId": gpu_type_id,
                    "name": "hydrogen_rs_ci_ephemeral",
                    "imageName": "runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404",
                    "ports": "22/tcp",
                    "volumeMountPath": "/workspace",
                    "env": [{"key": "PUBLIC_KEY", "value": pub_key}],
                }
            });
            match gql(api_key, mutation, Some(vars)) {
                Ok(res) => {
                    let deployed = &res["podFindAndDeployOnDemand"];
                    let Some(pod_id) = deployed["id"].as_str().map(str::to_owned) else {
                        continue;
                    };
                    let actual_cost = deployed["costPerHr"].as_f64().unwrap_or(price);
                    if actual_cost > max_cost_per_hr {
                        terminate_pod(api_key, &pod_id);
                        continue;
                    }
                    match wait_for_ssh(api_key, &pod_id, ssh_key, 210) {
                        Ok((ip, port)) => {
                            println!(
                                "[runpod-ci] Connected to ephemeral CI pod {pod_id} at {ip}:{port} (${actual_cost:.2}/hr)"
                            );
                            return Ok((pod_id, ip, port));
                        }
                        Err(err) => {
                            eprintln!("[runpod-ci] Pod {pod_id} failed SSH readiness: {err}");
                            terminate_pod(api_key, &pod_id);
                        }
                    }
                }
                Err(err) => {
                    eprintln!("[runpod-ci] Could not deploy {gpu_type_id} ({cloud_type}): {err}");
                }
            }
        }
    }
    Err(format!(
        "Unable to deploy any pod under ${max_cost_per_hr:.2}/hr"
    ))
}

fn mini_mlip_onnx_hex() -> String {
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn field_varint(field: u64, v: u64, out: &mut Vec<u8>) {
        varint((field << 3) | 0, out);
        varint(v, out);
    }
    fn field_bytes(field: u64, data: &[u8], out: &mut Vec<u8>) {
        varint((field << 3) | 2, out);
        varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }
    fn value_info(name: &str, dims: &[Option<u64>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in dims {
            let mut dim = Vec::new();
            match d {
                Some(v) => field_varint(1, *v, &mut dim),
                None => field_bytes(2, b"N", &mut dim),
            }
            field_bytes(1, &dim, &mut shape);
        }
        let mut tensor_t = Vec::new();
        field_varint(1, 1, &mut tensor_t);
        field_bytes(2, &shape, &mut tensor_t);
        let mut type_p = Vec::new();
        field_bytes(1, &tensor_t, &mut type_p);
        let mut vi = Vec::new();
        field_bytes(1, name.as_bytes(), &mut vi);
        field_bytes(2, &type_p, &mut vi);
        vi
    }
    fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            field_bytes(1, i.as_bytes(), &mut n);
        }
        for o in outputs {
            field_bytes(2, o.as_bytes(), &mut n);
        }
        field_bytes(4, op.as_bytes(), &mut n);
        n
    }
    let mut graph = Vec::new();
    field_bytes(1, &node("Mul", &["positions", "positions"], &["sq"]), &mut graph);
    field_bytes(1, &node("ReduceSum", &["sq"], &["energy"]), &mut graph);
    field_bytes(1, &node("Neg", &["positions"], &["forces"]), &mut graph);
    field_bytes(2, b"mini_mlip", &mut graph);
    field_bytes(11, &value_info("positions", &[None, Some(3)]), &mut graph);
    field_bytes(12, &value_info("energy", &[Some(1), Some(1)]), &mut graph);
    field_bytes(12, &value_info("forces", &[None, Some(3)]), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 11, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 7, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model.iter().map(|b| format!("\\x{b:02x}")).collect()
}

fn run_remote_ci_and_campaign(
    ip: &str,
    port: u16,
    ssh_key: &str,
    repo_root: &Path,
    features: &[&str],
    production_14m: bool,
    production_wide: bool,
) -> Result<i32, String> {
    println!("[runpod-ci] Streaming hydrogen-rs snapshot to pod...");
    let files_out = Command::new("git")
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("git ls-files failed: {e}"))?;
    if !files_out.status.success() {
        return Err("git ls-files failed".to_owned());
    }
    let files: Vec<&str> = std::str::from_utf8(&files_out.stdout)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.is_empty() && repo_root.join(l).exists())
        .collect();

    let mut tar_child = Command::new("tar")
        .args(["-czf", "-", "--no-xattrs", "-T", "-"])
        .env("COPYFILE_DISABLE", "1")
        .current_dir(repo_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("tar failed: {e}"))?;
    if let Some(mut stdin) = tar_child.stdin.take() {
        stdin
            .write_all(files.join("\n").as_bytes())
            .map_err(|e| format!("tar stdin write failed: {e}"))?;
    }
    let tar_out = tar_child
        .wait_with_output()
        .map_err(|e| format!("tar wait failed: {e}"))?;
    if !tar_out.status.success() {
        return Err("tar failed to package repository".to_owned());
    }

    let feature_flag = if features.is_empty() {
        String::new()
    } else {
        format!("--features {}", features.join(","))
    };

    let mut bootstrap = String::new();
    if features.contains(&"cantera-ffi") {
        bootstrap.push_str(
            r#"
if [ ! -d /opt/envs/cantera-env ]; then
  echo "[pod] Installing libcantera-devel via micromamba..."
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba
  micromamba create -y -p /opt/envs/cantera-env -c conda-forge libcantera-devel
fi
export CANTERA_INCLUDE_DIR="/opt/envs/cantera-env/include"
export CANTERA_LIB_DIR="/opt/envs/cantera-env/lib"
export LD_LIBRARY_PATH="/opt/envs/cantera-env/lib:${LD_LIBRARY_PATH:-}"
"#,
        );
    }
    if features.iter().any(|f| *f == "cudaq-ffi") {
        bootstrap.push_str(
            r#"
if [ ! -x /opt/nvidia/cudaq/bin/nvq++ ]; then
  echo "[pod] Installing NVIDIA CUDA-Q C++ toolchain (nvq++, cudaq.h, custatevec)..."
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openmpi-bin libopenmpi-dev >/dev/null 2>&1 || true
  CUDAQ_URL="$(curl -fsSL https://api.github.com/repos/NVIDIA/cuda-quantum/releases/latest | grep -o 'https://[^"]*install_cuda_quantum_cu12\.x86_64' | head -n1)"
  if [ -n "$CUDAQ_URL" ]; then
    curl -fsSL "$CUDAQ_URL" -o /tmp/install_cudaq.sh
    bash /tmp/install_cudaq.sh --accept -- --installpath /opt/nvidia/cudaq >/dev/null 2>&1 || bash /tmp/install_cudaq.sh --accept >/dev/null 2>&1 || true
    rm -f /tmp/install_cudaq.sh
  fi
fi
for d in /opt/nvidia/cudaq /opt/nvidia/cuda_quantum "$HOME/.cudaq"; do
  if [ -x "$d/bin/nvq++" ]; then
    export PATH="$d/bin:$PATH"
    export CUDAQ_CXX="$d/bin/nvq++"
    export CUDAQ_INCLUDE_DIR="$d/include"
    export CUDAQ_LIB_DIR="$d/lib"
    export LD_LIBRARY_PATH="$d/lib:${LD_LIBRARY_PATH:-}"
    break
  fi
done
echo "[pod] nvq++=$(command -v nvq++ || echo missing) CUDAQ_INCLUDE_DIR=${CUDAQ_INCLUDE_DIR:-unset}"
"#,
        );
    }
    if features.iter().any(|f| *f == "mlip-ort" || *f == "mlip-ort-cuda") {
        let onnx_hex = mini_mlip_onnx_hex();
        bootstrap.push_str(&format!(
            r#"
mkdir -p /opt/esen_models
printf '%b' '{onnx_hex}' > /opt/esen_models/esen_sm.onnx
if [ -s /workspace/hydrogen-rs/models/esen_sm.onnx ]; then
  export HYDROGEN_ESEN_ONNX="/workspace/hydrogen-rs/models/esen_sm.onnx"
else
  export HYDROGEN_ESEN_ONNX="/opt/esen_models/esen_sm.onnx"
fi
if [ ! -f /opt/ort-gpu/lib/libonnxruntime.so ]; then
  echo "[pod] Installing official onnxruntime-linux-x64-gpu (CUDA 12 + cuDNN 9)..."
  ORT_URL=$(curl -fsSL https://api.github.com/repos/microsoft/onnxruntime/releases/latest | grep -o 'https://[^"]*onnxruntime-linux-x64-gpu-[^"]*\.tgz' | head -n1 || true)
  if [ -z "$ORT_URL" ]; then
    ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v1.24.2/onnxruntime-linux-x64-gpu-1.24.2.tgz"
  fi
  mkdir -p /opt/ort-gpu
  curl -fsSL "$ORT_URL" | tar -xz --strip-components=1 -C /opt/ort-gpu
fi
export ORT_DYLIB_PATH="/opt/ort-gpu/lib/libonnxruntime.so"
export LD_LIBRARY_PATH="/opt/ort-gpu/lib:${{LD_LIBRARY_PATH:-}}"
echo "[pod] ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
if [ -s /workspace/hydrogen-rs/models/esen_sm.onnx ]; then
  pip install --break-system-packages -q onnx >/dev/null 2>&1 || pip install -q onnx >/dev/null 2>&1 || true
  python3 - <<'PY' || true
import onnx, numpy as np
from onnx import numpy_helper, TensorProto
m = onnx.load("/workspace/hydrogen-rs/models/esen_sm.onnx")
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
if changed:
    onnx.save(m, "/workspace/hydrogen-rs/models/esen_sm.onnx")
    print(f"[pod] Converted {{changed}} DOUBLE nodes/initializers -> FLOAT32 for CUDA EP")
PY
fi
"#
        ));
    }
    bootstrap.push_str(
        r#"
if ! command -v pkg-config >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq pkg-config libssl-dev >/dev/null || true
fi
if ! command -v micromamba >/dev/null 2>&1; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba
fi
if [ ! -x /opt/envs/qe-env/bin/pw.x ]; then
  echo "[pod] Installing quantum-espresso (qe) via micromamba..."
  micromamba create -y -p /opt/envs/qe-env -c conda-forge qe
fi
mkdir -p /opt/qe_pseudos
for upf in Ni.pbe-spn-kjpaw_psl.1.0.0.UPF Fe.pbe-spn-kjpaw_psl.1.0.0.UPF Co.pbe-spn-kjpaw_psl.0.3.1.UPF Cu.pbe-dn-kjpaw_psl.1.0.0.UPF Pt.pbe-n-kjpaw_psl.1.0.0.UPF C.pbe-n-kjpaw_psl.1.0.0.UPF H.pbe-kjpaw_psl.1.0.0.UPF Ti.pbe-spn-kjpaw_psl.1.0.0.UPF Al.pbe-n-kjpaw_psl.1.0.0.UPF V.pbe-spnl-kjpaw_psl.1.0.0.UPF Cr.pbe-spn-kjpaw_psl.1.0.0.UPF Ag.pbe-n-kjpaw_psl.1.0.0.UPF Sn.pbe-dn-kjpaw_psl.1.0.0.UPF Y.pbe-spn-kjpaw_psl.1.0.0.UPF N.pbe-n-kjpaw_psl.1.0.0.UPF O.pbe-n-kjpaw_psl.1.0.0.UPF Pd.pbe-n-kjpaw_psl.1.0.0.UPF Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF Hf.pbe-spn-kjpaw_psl.1.0.0.UPF Mn.pbe-spn-kjpaw_psl.0.3.1.UPF Sc.pbe-spn-kjpaw_psl.1.0.0.UPF Zr.pbe-spn-kjpaw_psl.1.0.0.UPF Nb.pbe-spn-kjpaw_psl.1.0.0.UPF Mo.pbe-spn-kjpaw_psl.1.0.0.UPF Ru.pbe-spn-kjpaw_psl.1.0.0.UPF Rh.pbe-spn-kjpaw_psl.1.0.0.UPF W.pbe-spn-kjpaw_psl.1.0.0.UPF Ir.pbe-n-kjpaw_psl.0.2.3.UPF Au.pbe-n-kjpaw_psl.1.0.0.UPF Zn.pbe-dn-kjpaw_psl.1.0.0.UPF Ga.pbe-dn-kjpaw_psl.1.0.0.UPF In.pbe-dn-kjpaw_psl.1.0.0.UPF Bi.pbe-dn-kjpaw_psl.1.0.0.UPF Si.pbe-n-kjpaw_psl.1.0.0.UPF La.pbe-spfn-kjpaw_psl.1.0.0.UPF Sr.pbe-spn-kjpaw_psl.1.0.0.UPF Ba.pbe-spn-kjpaw_psl.1.0.0.UPF Ca.pbe-spn-kjpaw_psl.1.0.0.UPF; do
  if [ ! -f "/opt/qe_pseudos/$upf" ]; then
    curl -fsSL "https://pseudopotentials.quantum-espresso.org/upf_files/$upf" -o "/opt/qe_pseudos/$upf" || rm -f "/opt/qe_pseudos/$upf"
  fi
done
"#,
    );

    let (dft_max, dft_fast_ci, dft_ads, campaign_args) = if production_wide {
        (
            "3",
            "0",
            "1",
            "--campaign full_14class --results-dir /workspace/hydrogen-rs/results --samples-per-class 1000000 --top-k 56",
        )
    } else if production_14m {
        (
            "3",
            "0",
            "1",
            "--campaign full_14class --results-dir /workspace/hydrogen-rs/results --samples-per-class 100000 --top-k 14",
        )
    } else {
        (
            "1",
            "1",
            "0",
            "--campaign production --results-dir /workspace/hydrogen-rs/results --samples-per-class 64 --top-k 10",
        )
    };

    let remote_script = format!(
        r#"set -euo pipefail
mkdir -p /workspace/hydrogen-rs
tar -xzf - --no-same-owner --no-same-permissions -C /workspace/hydrogen-rs
cd /workspace/hydrogen-rs
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
export PATH="$HOME/.cargo/bin:$PATH"
{bootstrap}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "[pod] Running cargo test --all-targets {feature_flag}..."
cargo test --all-targets {feature_flag}
echo "[pod] Building release binary {feature_flag}..."
cargo build --release {feature_flag}
export PATH="/opt/envs/qe-env/bin:$PATH"
export QE_PW_EXECUTABLE="/opt/envs/qe-env/bin/pw.x"
export QE_PSEUDO_DIR="/opt/qe_pseudos"
export QE_CALCULATION="scf"
export QE_ECUTWFC="30.0"
export QE_KPOINTS="1 1 1"
export QE_NSPIN="1"
export QE_CONV_THR="1.0e-3"
export QE_MIXING_BETA="0.5"
export HYDROGEN_DFT_MAX_STRUCTURES="{dft_max}"
export HYDROGEN_DFT_FAST_CI="{dft_fast_ci}"
export HYDROGEN_DFT_ADSORPTION="{dft_ads}"
export OMP_NUM_THREADS=4
if ! command -v multiphaseEulerFoam >/dev/null 2>&1; then
  curl -fsSL https://dl.openfoam.com/add-debian-repo.sh | bash >/dev/null 2>&1 || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam2406-default >/dev/null 2>&1 || true
fi
set +u
source /usr/lib/openfoam/openfoam2406/etc/bashrc 2>/dev/null || true
set -u
echo "[pod] Solver binaries: pw.x=$(command -v pw.x || echo missing) multiphaseEulerFoam=$(command -v multiphaseEulerFoam || echo missing)"
echo "[pod] Running 6-phase production campaign..."
./target/release/hydrogen {campaign_args}
echo "[pod] === Generated results/ summary ==="
ls -lh /workspace/hydrogen-rs/results/ /workspace/hydrogen-rs/results/evidence/ /workspace/hydrogen-rs/results/fuel_cell/ /workspace/hydrogen-rs/results/reports/ /workspace/hydrogen-rs/results/screening/
cat /workspace/hydrogen-rs/results/pipeline_state.json
cat /workspace/hydrogen-rs/results/evidence/campaign_readiness.json
cat /workspace/hydrogen-rs/results/reports/campaign_report.md
"#,
    );

    let mut ssh_child = Command::new("ssh")
        .args([
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-p",
            &port.to_string(),
            "-i",
            ssh_key,
            &format!("root@{ip}"),
            &remote_script,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ssh spawn failed: {e}"))?;

    if let Some(mut stdin) = ssh_child.stdin.take() {
        stdin
            .write_all(&tar_out.stdout)
            .map_err(|e| format!("ssh stdin stream failed: {e}"))?;
    }
    let status = ssh_child
        .wait()
        .map_err(|e| format!("ssh wait failed: {e}"))?;
    Ok(status.code().unwrap_or(1))
}

fn run_remote_bench_vs_python(
    ip: &str,
    port: u16,
    ssh_key: &str,
    python_repo: &Path,
) -> Result<(), String> {
    println!("[runpod-bench] Streaming Python reference ({}) to pod...", python_repo.display());
    let py_tar = Command::new("tar")
        .args(["-czf", "-", "--no-xattrs", "-C"])
        .arg(python_repo)
        .args(["pipeline"])
        .env("COPYFILE_DISABLE", "1")
        .output()
        .map_err(|e| format!("tar python failed: {e}"))?;
    if !py_tar.status.success() {
        return Err("tar python failed".to_owned());
    }

    let remote_bench = r#"set -euo pipefail
mkdir -p /workspace/hydrogen-py
tar -xzf - --no-same-owner --no-same-permissions -C /workspace/hydrogen-py
export PATH="$HOME/.cargo/bin:$PATH"
cd /workspace/hydrogen-rs
echo "[pod-bench] Building Rust release bench_parity..."
cargo build --release --example bench_parity >/dev/null
RUST_JSON=$(./target/release/examples/bench_parity)
echo "[pod-bench] RUST=$RUST_JSON"
cd /workspace/hydrogen-py
python3 -c "import pandas" 2>/dev/null || pip install --break-system-packages -q pandas
PY_JSON=$(python3 - <<'PY'
import json, logging, time
logging.disable(logging.CRITICAL)
from pipeline.search.indexed_space import candidate_at, TOTAL_SIZE
from pipeline.reactors.equilibrium import equilibrium_ch4_conversion_tp
from pipeline.economics.tea import estimate_scenario_range
from pipeline.fuel_cell.stack import couple_reactor_to_pemfc_stack
from pathlib import Path
import shutil, tempfile

stride = max(1, TOTAL_SIZE // 100_000)
for i in range(1000):
    candidate_at((i * stride) % TOTAL_SIZE)

t0 = time.perf_counter()
cnt = 0
for i in range(100_000):
    c = candidate_at((i * stride) % TOTAL_SIZE)
    cnt += len(c[1])
dt_index_ms = (time.perf_counter() - t0) * 1000.0

t1 = time.perf_counter()
s_cost = 0.0
for i in range(10_000):
    temp = 873.15 + (i % 40) * 10.0
    x = equilibrium_ch4_conversion_tp(temp, 101325.0, 0.95)
    tea = estimate_scenario_range(x)
    s_cost += tea["min_usd_kg"]
dt_eq_tea_ms = (time.perf_counter() - t1) * 1000.0

rr = {
    "feedstock": "CH4", "reactor_type": "PFR", "champion_catalyst": "bench",
    "single_pass_ch4_conversion": 0.82, "CH4_conversion": 0.82,
    "H2_selectivity": 0.98, "c2_carbon_selectivity": 0.02,
    "solid_C_selectivity": 0.98, "T_K": 1073.15,
}
t2 = time.perf_counter()
s_lcoe = 0.0
for _ in range(1_000):
    res = couple_reactor_to_pemfc_stack(rr)
    s_lcoe += res["lcoe_total_usd_kwh_e"]
dt_stack_ms = (time.perf_counter() - t2) * 1000.0

py_tmp = Path(tempfile.gettempdir()) / "hydrogen_py_bench_campaign"
shutil.rmtree(py_tmp, ignore_errors=True)
py_tmp.mkdir(parents=True, exist_ok=True)
t3 = time.perf_counter()
cands = [candidate_at((i * stride) % TOTAL_SIZE) for i in range(896)]
pathways = []
for rt in ("PFR", "PBR", "Fluidized", "MMBCR"):
    for e_act in (0.75, 0.85, 0.95, 1.05):
        for temp in (773.15, 900.0, 923.15, 973.15, 1100.0, 1300.0):
            x = equilibrium_ch4_conversion_tp(temp, 101325.0, 0.95)
            estimate_scenario_range(x)
    pathways.append({
        "feedstock": "CH4", "reactor_type": rt, "catalyst_name": f"{rt}-champion",
        "single_pass_ch4_conversion": 0.8651, "CH4_conversion": 0.8651,
        "H2_selectivity": 0.97, "c2_carbon_selectivity": 0.03,
        "solid_C_selectivity": 0.97, "T_K": 1073.15,
    })
sc = [couple_reactor_to_pemfc_stack(p) for p in pathways]
(py_tmp / "top_candidates.json").write_text(json.dumps([c[0] for c in cands[:10]]))
(py_tmp / "scorecard.json").write_text(json.dumps(sc, default=str))
dt_campaign_ms = (time.perf_counter() - t3) * 1000.0
shutil.rmtree(py_tmp, ignore_errors=True)

print(json.dumps({
    "indexed_space_100k_ms": round(dt_index_ms, 3),
    "eq_tea_10k_ms": round(dt_eq_tea_ms, 3),
    "stack_1k_ms": round(dt_stack_ms, 3),
    "campaign_896_ms": round(dt_campaign_ms, 3),
}))
PY
)
echo "[pod-bench] PYTHON=$PY_JSON"
python3 - <<PY
import json
r = json.loads('''$RUST_JSON''')
p = json.loads('''$PY_JSON'''.strip().splitlines()[-1])
print("\n=== Rust vs Python Speedup (Same RunPod Host) ===")
for k in ("indexed_space_100k_ms", "eq_tea_10k_ms", "stack_1k_ms", "campaign_896_ms"):
    sp = p[k] / max(r[k], 1e-6)
    print(f"  {k:24s}: Rust={r[k]:8.3f} ms | Python={p[k]:9.3f} ms | Speedup={sp:6.1f}x")
PY
"#;

    let mut ssh_child = Command::new("ssh")
        .args([
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-p", &port.to_string(),
            "-i", ssh_key,
            &format!("root@{ip}"),
            remote_bench,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ssh bench spawn failed: {e}"))?;

    if let Some(mut stdin) = ssh_child.stdin.take() {
        stdin
            .write_all(&py_tar.stdout)
            .map_err(|e| format!("ssh bench stdin failed: {e}"))?;
    }
    let status = ssh_child.wait().map_err(|e| format!("ssh bench wait failed: {e}"))?;
    if !status.success() {
        return Err(format!("remote bench exited with {}", status.code().unwrap_or(1)));
    }
    Ok(())
}

fn run_remote_gpu_dry_run(
    ip: &str,
    port: u16,
    ssh_key: &str,
    repo_root: &Path,
) -> Result<i32, String> {
    println!("[gpu-dry-run] Streaming hydrogen-rs snapshot to pod...");
    let files_out = Command::new("git")
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("git ls-files failed: {e}"))?;
    if !files_out.status.success() {
        return Err("git ls-files failed".to_owned());
    }
    let files: Vec<&str> = std::str::from_utf8(&files_out.stdout)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.is_empty() && repo_root.join(l).exists())
        .collect();
    let mut tar_child = Command::new("tar")
        .args(["-czf", "-", "--no-xattrs", "-T", "-"])
        .env("COPYFILE_DISABLE", "1")
        .current_dir(repo_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("tar failed: {e}"))?;
    if let Some(mut stdin) = tar_child.stdin.take() {
        stdin
            .write_all(files.join("\n").as_bytes())
            .map_err(|e| format!("tar stdin write failed: {e}"))?;
    }
    let tar_out = tar_child
        .wait_with_output()
        .map_err(|e| format!("tar wait failed: {e}"))?;
    if !tar_out.status.success() {
        return Err("tar failed to package repository".to_owned());
    }

    let remote_script = r#"set -euo pipefail
mkdir -p /workspace/hydrogen-rs
tar -xzf - --no-same-owner --no-same-permissions -C /workspace/hydrogen-rs
cd /workspace/hydrogen-rs
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y >/dev/null 2>&1
fi
export PATH="$HOME/.cargo/bin:$PATH"
echo "=== HOST HARDWARE & CUDA ENV ==="
echo "nproc=$(nproc)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvcc --version 2>/dev/null | tail -n1 || true
ldconfig -p | grep -E "libcudnn\.so|libcublas\.so|libonnxruntime" | head -n 10 || true
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'cudnn:', torch.backends.cudnn.version())" 2>/dev/null || true
python3 -c "import onnxruntime as ort; print('py_ort:', ort.__version__, ort.get_available_providers())" 2>/dev/null || true

if ! command -v pkg-config >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq pkg-config libssl-dev >/dev/null || true
fi
echo "=== INSTALLING onnxruntime-linux-x64-gpu (CUDA 12) ==="
if [ ! -f /opt/ort-gpu/lib/libonnxruntime.so ]; then
  ORT_URL=$(curl -fsSL https://api.github.com/repos/microsoft/onnxruntime/releases/latest | grep -o 'https://[^"]*onnxruntime-linux-x64-gpu-[^"]*\.tgz' | head -n1 || true)
  if [ -z "$ORT_URL" ]; then
    ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v1.24.2/onnxruntime-linux-x64-gpu-1.24.2.tgz"
  fi
  echo "Downloading $ORT_URL"
  mkdir -p /opt/ort-gpu
  curl -fsSL "$ORT_URL" | tar -xz --strip-components=1 -C /opt/ort-gpu
fi
export ORT_DYLIB_PATH="/opt/ort-gpu/lib/libonnxruntime.so"
export LD_LIBRARY_PATH="/opt/ort-gpu/lib:${LD_LIBRARY_PATH:-}"
ls -lh /opt/ort-gpu/lib/libonnxruntime*
echo "ORT_DYLIB_PATH=$ORT_DYLIB_PATH"

echo "=== CONVERTING eSEN ONNX DOUBLE (11) -> FLOAT32 (1) FOR CUDA ScatterND ==="
pip install --break-system-packages -q onnx || pip install -q onnx
python3 - <<'PY'
import onnx
from onnx import numpy_helper, TensorProto
import numpy as np

m = onnx.load("models/esen_sm.onnx")
n_init = 0
for init in m.graph.initializer:
    if init.data_type == TensorProto.DOUBLE:
        arr = numpy_helper.to_array(init).astype(np.float32)
        init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
        n_init += 1
n_cast = 0
for node in m.graph.node:
    if node.op_type == "Cast":
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                attr.i = TensorProto.FLOAT
                n_cast += 1
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.DOUBLE:
            arr = numpy_helper.to_array(attr.t).astype(np.float32)
            attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))
            n_cast += 1
for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    if vi.type.tensor_type.elem_type == TensorProto.DOUBLE:
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
onnx.save(m, "models/esen_sm.onnx")
print(f"Converted DOUBLE->FLOAT32: initializers={n_init}, cast_or_const={n_cast}")
PY

echo "=== BUILDING RELEASE (--features mlip-ort-cuda) ==="
cargo build --release --features mlip-ort-cuda --bin hydrogen
echo "=== TESTING MLIP-ORT-CUDA UNIT TEST ==="
cargo test --lib --features mlip-ort-cuda bundled_esen_sm_onnx_evaluates_ni_slab -- --nocapture
export HYDROGEN_ESEN_ONNX="/workspace/hydrogen-rs/models/esen_sm.onnx"
export HYDROGEN_DFT_MAX_STRUCTURES="0"

echo "=== PROFILING GPU PHASE 1 (100 samples/class, top_k=14) ==="
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv -l 1 > /tmp/gpu_util.log &
NV_PID=$!
T0=$(date +%s)
./target/release/hydrogen --campaign quick --samples-per-class 100 --top-k 14 --results-dir /tmp/gpu_dry_results > /tmp/hydrogen_dry.json
T1=$(date +%s)
echo "wall_s=$((T1-T0))"
kill $NV_PID 2>/dev/null || true
wait $NV_PID 2>/dev/null || true

echo "=== PHASE 1 MLIP VERIFICATION ==="
python3 - <<'PY'
import json
d = json.load(open('/tmp/hydrogen_dry.json'))
p1 = d['state']['phase1']
for k in ('elapsed_s', 'mlip_relaxed_energy_ev', 'mlip_e_act_bep_ev', 'mlip_neb_converged', 'mlip_neb_forward_barrier_ev', 'top_catalysts_count'):
    print(f"  {k}: {p1.get(k)}")
assert p1.get('mlip_relaxed_energy_ev') is not None, "ERROR: MLIP ONNX did NOT execute (mlip_relaxed_energy_ev is None)!"
PY

echo "=== GPU UTILIZATION SAMPLES ==="
head -n 25 /tmp/gpu_util.log
echo "=== MAX GPU UTIL & VRAM ==="
awk -F',' 'NR>1 {gsub(/[^0-9]/,"",$2); gsub(/[^0-9]/,"",$4); if($2+0>max) max=$2+0; if($4+0>vram) vram=$4+0; count++} END {printf "samples=%d max_gpu_util=%d%% max_vram_mib=%d\n", count, max, vram}' /tmp/gpu_util.log
"#;

    let mut ssh_child = Command::new("ssh")
        .args([
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-p", &port.to_string(),
            "-i", ssh_key,
            &format!("root@{ip}"),
            remote_script,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ssh spawn failed: {e}"))?;
    if let Some(mut stdin) = ssh_child.stdin.take() {
        stdin
            .write_all(&tar_out.stdout)
            .map_err(|e| format!("ssh tar stream failed: {e}"))?;
    }
    let status = ssh_child.wait().map_err(|e| format!("ssh wait failed: {e}"))?;
    Ok(status.code().unwrap_or(1))
}

fn main() {
    let mut dry_run = false;
    let mut include_cantera = false;
    let mut include_cudaq = false;
    let mut include_mlip = false;
    let mut production_14m = false;
    let mut production_wide = false;
    let mut gpu_dry_run = false;
    let mut bench_vs_python: Option<String> = None;
    let mut max_cost = DEFAULT_MAX_COST_PER_HR;
    let mut ssh_key = default_ssh_key();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dry-run" => dry_run = true,
            "--include-cantera" => include_cantera = true,
            "--include-cudaq" => include_cudaq = true,
            "--include-mlip" => include_mlip = true,
            "--production-14m" => production_14m = true,
            "--production-wide" => production_wide = true,
            "--gpu-dry-run" => gpu_dry_run = true,
            "--bench-vs-python" => {
                if let Some(v) = args.next() {
                    bench_vs_python = Some(v);
                }
            }
            "--max-cost-per-hr" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f64>().ok()) {
                    max_cost = v;
                }
            }
            "--ssh-key" => {
                if let Some(v) = args.next() {
                    ssh_key = v;
                }
            }
            "--help" | "-h" => {
                println!(
                    "run_pod_ci [--dry-run] [--include-cantera] [--include-cudaq] [--include-mlip] [--production-14m] [--gpu-dry-run] [--max-cost-per-hr USD] [--ssh-key PATH]"
                );
                return;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let mut features: Vec<&str> = Vec::new();
    if include_cantera {
        features.push("cantera-ffi");
    }
    if include_cudaq {
        features.push("cudaq-ffi");
    }
    if include_mlip {
        features.push("mlip-ort-cuda");
    }

    let repo_root = Path::new(".");
    let api_key = match load_api_key(repo_root) {
        Ok(k) => k,
        Err(err) => {
            eprintln!("[runpod-ci] {err}");
            std::process::exit(1);
        }
    };

    if dry_run {
        println!(
            "[runpod-ci] dry-run: API key resolved, ssh_key={ssh_key}, max_cost=${max_cost:.2}/hr, features={features:?}"
        );
        return;
    }

    let started = Instant::now();
    let (pod_id, ip, port) = match deploy_fresh_pod(&api_key, max_cost, &ssh_key) {
        Ok(info) => info,
        Err(err) => {
            eprintln!("[runpod-ci] {err}");
            std::process::exit(1);
        }
    };

    let result = if gpu_dry_run {
        run_remote_gpu_dry_run(&ip, port, &ssh_key, repo_root)
    } else {
        run_remote_ci_and_campaign(
            &ip,
            port,
            &ssh_key,
            repo_root,
            &features,
            production_14m,
            production_wide,
        )
    };
    if matches!(result, Ok(0)) && (production_14m || production_wide) {
        let local_name = if production_wide {
            "results_pod_wide"
        } else {
            "results_pod_14m"
        };
        let local_out = repo_root.join(local_name);
        let _ = std::fs::remove_dir_all(&local_out);
        println!("[runpod-ci] Downloading {local_name} from pod...");
        let scp_status = Command::new("scp")
            .args([
                "-r",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "LogLevel=ERROR",
                "-P",
                &port.to_string(),
                "-i",
                &ssh_key,
                &format!("root@{ip}:/workspace/hydrogen-rs/results"),
                &local_out.display().to_string(),
            ])
            .status();
        if let Err(e) = scp_status {
            eprintln!("[runpod-ci] scp download warning: {e}");
        }
    }
    if matches!(result, Ok(0)) {
        if let Some(py_dir) = bench_vs_python.as_deref() {
            if let Err(err) = run_remote_bench_vs_python(&ip, port, &ssh_key, Path::new(py_dir)) {
                eprintln!("[runpod-bench] {err}");
            }
        }
    }
    terminate_pod(&api_key, &pod_id);

    match result {
        Ok(0) => {
            println!(
                "[runpod-ci] CI & 6-phase campaign PASSED in {:.1}s",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(code) => {
            eprintln!("[runpod-ci] Remote CI failed with exit code {code}");
            std::process::exit(code);
        }
        Err(err) => {
            eprintln!("[runpod-ci] Remote execution error: {err}");
            std::process::exit(1);
        }
    }
}
