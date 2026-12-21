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
    gpu_type_filter: Option<&str>,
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
        let display = g["displayName"].as_str().unwrap_or_default();
        if let Some(filter) = gpu_type_filter {
            let f_low = filter.to_ascii_lowercase();
            if gid.to_ascii_lowercase() != f_low && display.to_ascii_lowercase() != f_low {
                continue;
            }
        } else if !gid.starts_with("NVIDIA") || g["secureCloud"].as_bool() != Some(true) {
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
            "No Secure Cloud NVIDIA GPU (filter={gpu_type_filter:?}) available under ${max_cost_per_hr:.2}/hr"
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

struct RemoteTarget {
    user_host: String,
    port: u16,
    ssh_key: String,
    strict_host_key: bool,
    work_dir: String,
    deps_dir: String,
    bin_dir: String,
    allow_apt: bool,
    cuda_visible_devices: Option<String>,
    dft_workers: Option<usize>,
    rayon_threads: Option<usize>,
    ort_streams: Option<usize>,
    batch_size: Option<usize>,
    qe_relax: bool,
    skip_models: bool,
    nice_level: Option<i32>,
}

impl RemoteTarget {
    fn ssh_opts(&self, port_flag: &str) -> Vec<String> {
        let mut args = Vec::new();
        if self.strict_host_key {
            args.extend(["-o".to_owned(), "StrictHostKeyChecking=accept-new".to_owned()]);
            args.extend(["-o".to_owned(), "BatchMode=yes".to_owned()]);
        } else {
            args.extend(["-o".to_owned(), "StrictHostKeyChecking=no".to_owned()]);
            args.extend(["-o".to_owned(), "UserKnownHostsFile=/dev/null".to_owned()]);
        }
        args.extend(["-o".to_owned(), "LogLevel=ERROR".to_owned()]);
        args.extend([port_flag.to_owned(), self.port.to_string()]);
        args.extend(["-i".to_owned(), self.ssh_key.clone()]);
        args
    }

    fn shell_preamble(&self) -> String {
        let mut s = format!(
            "export WORK_DIR=\"{}\"\nexport DEPS_DIR=\"{}\"\nexport BIN_DIR=\"{}\"\nexport ALLOW_APT=\"{}\"\nexport CUDA_DEVICE_ORDER=\"PCI_BUS_ID\"\nexport PATH=\"$HOME/.cargo/bin:$BIN_DIR:$PATH\"\n",
            self.work_dir,
            self.deps_dir,
            self.bin_dir,
            if self.allow_apt { "1" } else { "0" },
        );
        if let Some(ref devs) = self.cuda_visible_devices {
            s.push_str(&format!("export CUDA_VISIBLE_DEVICES=\"{devs}\"\n"));
            let first = devs.split(',').map(str::trim).find(|t| !t.is_empty()).unwrap_or("0");
            s.push_str(&format!("export GPU_SEL=\"{first}\"\n"));
        } else {
            s.push_str("export GPU_SEL=\"0\"\n");
        }
        if let Some(n) = self.dft_workers {
            s.push_str(&format!("export HYDROGEN_DFT_WORKERS=\"{n}\"\n"));
        }
        if let Some(n) = self.rayon_threads {
            s.push_str(&format!("export RAYON_NUM_THREADS=\"{n}\"\n"));
        }
        if let Some(n) = self.ort_streams {
            s.push_str(&format!("export HYDROGEN_ORT_STREAMS=\"{n}\"\n"));
        }
        if let Some(n) = self.batch_size {
            s.push_str(&format!("export HYDROGEN_ESEN_BATCH_SIZE=\"{n}\"\n"));
        }
        if self.qe_relax {
            s.push_str("export QE_CALCULATION=\"relax\"\nexport QE_NSTEP=\"15\"\nexport QE_FORC_CONV_THR=\"2.0e-3\"\n");
        }
        if let Some(n) = self.nice_level {
            s.push_str(&format!("export RUN_PREFIX=\"nice -n {n}\"\n"));
        } else {
            s.push_str("export RUN_PREFIX=\"\"\n");
        }
        s
    }
}

const REMOTE_SETUP_WORKSPACE_AND_RUST: &str = r#"mkdir -p "$WORK_DIR/hydrogen-rs" "$DEPS_DIR" "$BIN_DIR"
tar -xzf - --no-same-owner --no-same-permissions -C "$WORK_DIR/hydrogen-rs"
cd "$WORK_DIR/hydrogen-rs"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y >/dev/null 2>&1
fi
export PATH="$HOME/.cargo/bin:$BIN_DIR:$PATH"
if [ -z "${RUSTUP_TOOLCHAIN:-}" ] && command -v rustup >/dev/null 2>&1; then
  RUST_MINOR=$(rustc --version 2>/dev/null | sed -nE 's/^rustc 1\.([0-9]+)\..*/\1/p')
  if [ -n "$RUST_MINOR" ] && [ "$RUST_MINOR" -lt 92 ]; then
    for tc in stable $(rustup toolchain list | awk '{print $1}' | grep -E '^1\.(9[2-9]|[1-9][0-9]{2})\.' | sort -Vr); do
      TC_MINOR=$(RUSTUP_TOOLCHAIN="$tc" rustc --version 2>/dev/null | sed -nE 's/^rustc 1\.([0-9]+)\..*/\1/p' || true)
      if [ -n "$TC_MINOR" ] && [ "$TC_MINOR" -ge 92 ]; then
        export RUSTUP_TOOLCHAIN="$tc"
        echo "[remote] Default rustc is <1.92; using RUSTUP_TOOLCHAIN=$RUSTUP_TOOLCHAIN (without changing host default)"
        break
      fi
    done
  fi
fi
if ! command -v pkg-config >/dev/null 2>&1; then
  if [ "$ALLOW_APT" = "1" ]; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq pkg-config libssl-dev >/dev/null || true
  else
    echo "[remote] Warning: pkg-config missing and ALLOW_APT=0; continuing"
  fi
fi"#;

const REMOTE_ENSURE_MICROMAMBA: &str = r#"if ! command -v micromamba >/dev/null 2>&1; then
  mkdir -p "$BIN_DIR"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" --strip-components=1 bin/micromamba >/dev/null 2>&1
fi"#;

const REMOTE_SETUP_ORT_GPU_AND_FP32: &str = r#"ORT_MIN_VER="1.32.0"
ORT_CUR_VER=$(cat "$DEPS_DIR/ort-gpu/VERSION_NUMBER" 2>/dev/null | tr -d '[:space:]' || true)
if [ ! -f "$DEPS_DIR/ort-gpu/lib/libonnxruntime.so" ] || [ "$(printf '%s\n%s\n' "$ORT_MIN_VER" "$ORT_CUR_VER" | sort -V | head -n1)" != "$ORT_MIN_VER" ]; then
  echo "[remote] Installing official onnxruntime-linux-x64-gpu_cuda12 (CUDA 12 + cuDNN 9, >= $ORT_MIN_VER)..."
  ORT_URL=$(curl -fsSL https://api.github.com/repos/microsoft/onnxruntime/releases/latest | grep -oE 'https://[^"]*onnxruntime-linux-x64-gpu_cuda12-[^"]*\.tgz' | head -n1 || true)
  if [ -z "$ORT_URL" ]; then
    ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz"
  fi
  echo "[remote] Downloading $ORT_URL"
  rm -rf "$DEPS_DIR/ort-gpu"
  mkdir -p "$DEPS_DIR/ort-gpu"
  curl -fsSL "$ORT_URL" | tar -xz --strip-components=1 -C "$DEPS_DIR/ort-gpu"
fi
export ORT_DYLIB_PATH="$DEPS_DIR/ort-gpu/lib/libonnxruntime.so"
export LD_LIBRARY_PATH="$DEPS_DIR/ort-gpu/lib:${LD_LIBRARY_PATH:-}"
if ! ldconfig -p 2>/dev/null | grep -q 'libcudnn\.so\.9'; then
  if [ ! -d "$DEPS_DIR/envs/ort-cuda-env/lib" ]; then
    echo "[remote] Installing user-space CUDA 12 + cuDNN 9 + onnx runtime via micromamba..."
    if ! command -v micromamba >/dev/null 2>&1; then
      mkdir -p "$BIN_DIR"
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" --strip-components=1 bin/micromamba >/dev/null 2>&1
    fi
    micromamba create -y -p "$DEPS_DIR/envs/ort-cuda-env" -c conda-forge \
      cuda-version=12.8 cudnn>=9 cuda-cudart libcublas libcufft libcurand libcusparse libnvjitlink onnx >/dev/null 2>&1
  fi
  export LD_LIBRARY_PATH="$DEPS_DIR/envs/ort-cuda-env/lib:$LD_LIBRARY_PATH"
fi
echo "[remote] ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
if [ -s "$WORK_DIR/hydrogen-rs/models/esen_sm.onnx" ]; then
  ONNX_PY="python3"
  if [ -x "$DEPS_DIR/envs/ort-cuda-env/bin/python" ]; then
    ONNX_PY="$DEPS_DIR/envs/ort-cuda-env/bin/python"
  elif ! python3 -c "import onnx" >/dev/null 2>&1; then
    pip install --break-system-packages -q onnx >/dev/null 2>&1 || pip install --user -q onnx >/dev/null 2>&1 || true
  fi
  "$ONNX_PY" - "$WORK_DIR/hydrogen-rs/models/esen_sm.onnx" <<'PY' || true
import sys, onnx, numpy as np
from onnx import numpy_helper, TensorProto
model_path = sys.argv[1]
m = onnx.load(model_path)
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
    onnx.save(m, model_path)
    print(f"[remote] Converted {changed} DOUBLE nodes/initializers -> FLOAT32 for CUDA EP")
PY
fi"#;

const REMOTE_SETUP_QE_AND_UPFS: &str = r#"if [ ! -x "$DEPS_DIR/envs/qe-env/bin/pw.x" ]; then
  if ! command -v micromamba >/dev/null 2>&1; then
    mkdir -p "$BIN_DIR"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$BIN_DIR" --strip-components=1 bin/micromamba >/dev/null 2>&1
  fi
  echo "[remote] Installing quantum-espresso (qe) via micromamba..."
  micromamba create -y -p "$DEPS_DIR/envs/qe-env" -c conda-forge qe >/dev/null 2>&1
fi
mkdir -p "$DEPS_DIR/qe_pseudos"
for upf in Ni.pbe-spn-kjpaw_psl.1.0.0.UPF Fe.pbe-spn-kjpaw_psl.1.0.0.UPF Co.pbe-spn-kjpaw_psl.0.3.1.UPF Cu.pbe-dn-kjpaw_psl.1.0.0.UPF Pt.pbe-n-kjpaw_psl.1.0.0.UPF C.pbe-n-kjpaw_psl.1.0.0.UPF H.pbe-kjpaw_psl.1.0.0.UPF Ti.pbe-spn-kjpaw_psl.1.0.0.UPF Al.pbe-n-kjpaw_psl.1.0.0.UPF V.pbe-spnl-kjpaw_psl.1.0.0.UPF Cr.pbe-spn-kjpaw_psl.1.0.0.UPF Ag.pbe-n-kjpaw_psl.1.0.0.UPF Sn.pbe-dn-kjpaw_psl.1.0.0.UPF Y.pbe-spn-kjpaw_psl.1.0.0.UPF N.pbe-n-kjpaw_psl.1.0.0.UPF O.pbe-n-kjpaw_psl.1.0.0.UPF Pd.pbe-n-kjpaw_psl.1.0.0.UPF Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF Hf.pbe-spn-kjpaw_psl.1.0.0.UPF Mn.pbe-spn-kjpaw_psl.0.3.1.UPF Sc.pbe-spn-kjpaw_psl.1.0.0.UPF Zr.pbe-spn-kjpaw_psl.1.0.0.UPF Nb.pbe-spn-kjpaw_psl.1.0.0.UPF Mo.pbe-spn-kjpaw_psl.1.0.0.UPF Ru.pbe-spn-kjpaw_psl.1.0.0.UPF Rh.pbe-spn-kjpaw_psl.1.0.0.UPF W.pbe-spn-kjpaw_psl.1.0.0.UPF Ir.pbe-n-kjpaw_psl.0.2.3.UPF Au.pbe-n-kjpaw_psl.1.0.0.UPF Zn.pbe-dn-kjpaw_psl.1.0.0.UPF Ga.pbe-dn-kjpaw_psl.1.0.0.UPF In.pbe-dn-kjpaw_psl.1.0.0.UPF Bi.pbe-dn-kjpaw_psl.1.0.0.UPF Si.pbe-n-kjpaw_psl.1.0.0.UPF La.pbe-spfn-kjpaw_psl.1.0.0.UPF Sr.pbe-spn-kjpaw_psl.1.0.0.UPF Ba.pbe-spn-kjpaw_psl.1.0.0.UPF Ca.pbe-spn-kjpaw_psl.1.0.0.UPF; do
  if [ ! -f "$DEPS_DIR/qe_pseudos/$upf" ]; then
    curl -fsSL "https://pseudopotentials.quantum-espresso.org/upf_files/$upf" -o "$DEPS_DIR/qe_pseudos/$upf" || rm -f "$DEPS_DIR/qe_pseudos/$upf"
  fi
done
export PATH="$DEPS_DIR/envs/qe-env/bin:$PATH"
export QE_PW_EXECUTABLE="$DEPS_DIR/envs/qe-env/bin/pw.x"
export QE_PSEUDO_DIR="$DEPS_DIR/qe_pseudos"
export QE_CALCULATION="${QE_CALCULATION:-scf}"
export QE_ECUTWFC="${QE_ECUTWFC:-45.0}"
export QE_KPOINTS="${QE_KPOINTS:-1 1 1}"
export QE_CONV_THR="${QE_CONV_THR:-1.0e-5}"
export QE_MIXING_BETA="${QE_MIXING_BETA:-0.15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}""#;

fn package_repo_tarball(repo_root: &Path, skip_models: bool) -> Result<Vec<u8>, String> {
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
        .filter(|l| {
            !l.is_empty()
                && repo_root.join(l).exists()
                && !(skip_models && l.starts_with("models/") && l.ends_with(".onnx"))
        })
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
    Ok(tar_out.stdout)
}

fn run_remote_script_with_stdin(
    target: &RemoteTarget,
    remote_script: &str,
    stdin_bytes: &[u8],
) -> Result<i32, String> {
    let mut ssh_args = target.ssh_opts("-p");
    ssh_args.push(target.user_host.clone());
    ssh_args.push(remote_script.to_owned());
    let mut ssh_child = Command::new("ssh")
        .args(&ssh_args)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ssh spawn failed: {e}"))?;
    if let Some(mut stdin) = ssh_child.stdin.take() {
        stdin
            .write_all(stdin_bytes)
            .map_err(|e| format!("ssh stdin stream failed: {e}"))?;
    }
    let status = ssh_child
        .wait()
        .map_err(|e| format!("ssh wait failed: {e}"))?;
    Ok(status.code().unwrap_or(1))
}

fn run_remote_ci_and_campaign(
    target: &RemoteTarget,
    repo_root: &Path,
    features: &[&str],
    production_14m: bool,
    production_wide: bool,
    production_140m: bool,
) -> Result<i32, String> {
    println!("[remote-ci] Streaming hydrogen-rs snapshot to {}...", target.user_host);
    let tar_bytes = package_repo_tarball(repo_root, target.skip_models)?;

    let feature_flag = if features.is_empty() {
        String::new()
    } else {
        format!("--features {}", features.join(","))
    };

    let mut bootstrap = String::new();
    if features.contains(&"cantera-ffi") {
        bootstrap.push_str(&format!(
            r#"
if [ ! -d "$DEPS_DIR/envs/cantera-env" ]; then
  echo "[remote] Installing libcantera-devel via micromamba..."
  {REMOTE_ENSURE_MICROMAMBA}
  micromamba create -y -p "$DEPS_DIR/envs/cantera-env" -c conda-forge libcantera-devel
fi
export CANTERA_INCLUDE_DIR="$DEPS_DIR/envs/cantera-env/include"
export CANTERA_LIB_DIR="$DEPS_DIR/envs/cantera-env/lib"
export LD_LIBRARY_PATH="$DEPS_DIR/envs/cantera-env/lib:${{LD_LIBRARY_PATH:-}}"
"#
        ));
    }
    if features.iter().any(|f| *f == "cudaq-ffi") {
        bootstrap.push_str(
            r#"
if [ ! -x /opt/nvidia/cudaq/bin/nvq++ ] && [ "$ALLOW_APT" = "1" ]; then
  echo "[remote] Installing NVIDIA CUDA-Q C++ toolchain (nvq++, cudaq.h, custatevec)..."
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openmpi-bin libopenmpi-dev >/dev/null 2>&1 || true
  CUDAQ_URL="$(curl -fsSL https://api.github.com/repos/NVIDIA/cuda-quantum/releases/latest | grep -o 'https://[^"]*install_cuda_quantum_cu12\.x86_64' | head -n1)"
  if [ -n "$CUDAQ_URL" ]; then
    curl -fsSL "$CUDAQ_URL" -o /tmp/install_cudaq.sh
    bash /tmp/install_cudaq.sh --accept -- --installpath /opt/nvidia/cudaq >/dev/null 2>&1 || bash /tmp/install_cudaq.sh --accept >/dev/null 2>&1 || true
    rm -f /tmp/install_cudaq.sh
  fi
fi
for d in "$DEPS_DIR/cudaq" /opt/nvidia/cudaq /opt/nvidia/cuda_quantum "$HOME/.cudaq"; do
  if [ -x "$d/bin/nvq++" ]; then
    export PATH="$d/bin:$PATH"
    export CUDAQ_CXX="$d/bin/nvq++"
    export CUDAQ_INCLUDE_DIR="$d/include"
    export CUDAQ_LIB_DIR="$d/lib"
    export LD_LIBRARY_PATH="$d/lib:${LD_LIBRARY_PATH:-}"
    break
  fi
done
echo "[remote] nvq++=$(command -v nvq++ || echo missing) CUDAQ_INCLUDE_DIR=${CUDAQ_INCLUDE_DIR:-unset}"
"#,
        );
    }
    if features.iter().any(|f| *f == "mlip-ort" || *f == "mlip-ort-cuda") {
        let onnx_hex = mini_mlip_onnx_hex();
        bootstrap.push_str(&format!(
            r#"
mkdir -p "$DEPS_DIR/esen_models"
printf '%b' '{onnx_hex}' > "$DEPS_DIR/esen_models/esen_sm.onnx"
if [ -s "$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx" ]; then
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx"
elif [ -s "$WORK_DIR/hydrogen-rs/models/esen_sm.onnx" ]; then
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm.onnx"
else
  export HYDROGEN_ESEN_ONNX="$DEPS_DIR/esen_models/esen_sm.onnx"
fi
{REMOTE_SETUP_ORT_GPU_AND_FP32}
"#
        ));
    }
    bootstrap.push('\n');
    bootstrap.push_str(REMOTE_SETUP_QE_AND_UPFS);

    let (dft_max, dft_fast_ci, dft_ads, campaign_args) = if production_140m {
        (
            "3",
            "0",
            "1",
            "--campaign full_14class --results-dir \"$WORK_DIR/hydrogen-rs/results\" --samples-per-class 10000000 --top-k 112",
        )
    } else if production_wide {
        (
            "3",
            "0",
            "1",
            "--campaign full_14class --results-dir \"$WORK_DIR/hydrogen-rs/results\" --samples-per-class 1000000 --top-k 56",
        )
    } else if production_14m {
        (
            "3",
            "0",
            "1",
            "--campaign full_14class --results-dir \"$WORK_DIR/hydrogen-rs/results\" --samples-per-class 100000 --top-k 14",
        )
    } else {
        (
            "1",
            "1",
            "0",
            "--campaign production --results-dir \"$WORK_DIR/hydrogen-rs/results\" --samples-per-class 64 --top-k 10",
        )
    };

    let preamble = target.shell_preamble();
    let remote_script = format!(
        r#"set -euo pipefail
{preamble}
{REMOTE_SETUP_WORKSPACE_AND_RUST}
{bootstrap}
nvidia-smi -i "$GPU_SEL" --query-gpu=index,name,memory.free,memory.total --format=csv,noheader || true
echo "[remote] Running cargo test --all-targets {feature_flag}..."
env -u QE_NSPIN -u QE_CALCULATION -u QE_ECUTWFC -u QE_KPOINTS -u QE_CONV_THR -u QE_MIXING_BETA -u QE_NSTEP -u QE_FORC_CONV_THR HYDROGEN_DFT_MAX_STRUCTURES=0 $RUN_PREFIX cargo test --all-targets {feature_flag}
echo "[remote] Building release binary {feature_flag}..."
$RUN_PREFIX cargo build --release {feature_flag}
export HYDROGEN_DFT_MAX_STRUCTURES="{dft_max}"
export HYDROGEN_DFT_FAST_CI="{dft_fast_ci}"
export HYDROGEN_DFT_ADSORPTION="{dft_ads}"
if ! command -v multiphaseEulerFoam >/dev/null 2>&1 && [ "$ALLOW_APT" = "1" ]; then
  curl -fsSL https://dl.openfoam.com/add-debian-repo.sh | bash >/dev/null 2>&1 || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam2406-default >/dev/null 2>&1 || true
fi
set +u
source /usr/lib/openfoam/openfoam2406/etc/bashrc 2>/dev/null || true
set -u
echo "[remote] Solver binaries: pw.x=$(command -v pw.x || echo missing) multiphaseEulerFoam=$(command -v multiphaseEulerFoam || echo missing)"
echo "[remote] Running 6-phase production campaign..."
rm -rf "$WORK_DIR/hydrogen-rs/results"
$RUN_PREFIX ./target/release/hydrogen {campaign_args}
rm -rf "$WORK_DIR/hydrogen-rs/results/dft"/*/tmp
echo "[remote] === Generated results/ summary ==="
ls -lh "$WORK_DIR/hydrogen-rs/results/" "$WORK_DIR/hydrogen-rs/results/evidence/" "$WORK_DIR/hydrogen-rs/results/fuel_cell/" "$WORK_DIR/hydrogen-rs/results/reports/" "$WORK_DIR/hydrogen-rs/results/screening/"
cat "$WORK_DIR/hydrogen-rs/results/pipeline_state.json"
cat "$WORK_DIR/hydrogen-rs/results/evidence/campaign_readiness.json"
cat "$WORK_DIR/hydrogen-rs/results/reports/campaign_report.md"
"#,
    );

    run_remote_script_with_stdin(target, &remote_script, &tar_bytes)
}

fn run_remote_bench_vs_python(
    target: &RemoteTarget,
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

    let preamble = target.shell_preamble();
    let remote_bench = format!(
        r#"set -euo pipefail
{preamble}
mkdir -p "$WORK_DIR/hydrogen-py"
tar -xzf - --no-same-owner --no-same-permissions -C "$WORK_DIR/hydrogen-py"
cd "$WORK_DIR/hydrogen-rs"
echo "[remote-bench] Building Rust release bench_parity..."
cargo build --release --example bench_parity >/dev/null
RUST_JSON=$(./target/release/examples/bench_parity)
echo "[remote-bench] RUST=$RUST_JSON"
cd "$WORK_DIR/hydrogen-py""#
    );
    let remote_bench_tail = r#"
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

    let full_bench = format!("{remote_bench}\n{remote_bench_tail}");
    let code = run_remote_script_with_stdin(target, &full_bench, &py_tar.stdout)?;
    if code != 0 {
        return Err(format!("remote bench exited with {code}"));
    }
    Ok(())
}

fn run_remote_gpu_dry_run(
    target: &RemoteTarget,
    repo_root: &Path,
) -> Result<i32, String> {
    println!("[gpu-dry-run] Streaming hydrogen-rs snapshot to {}...", target.user_host);
    let tar_bytes = package_repo_tarball(repo_root, target.skip_models)?;
    let preamble = target.shell_preamble();
    let remote_script = format!(
        r#"set -euo pipefail
{preamble}
{REMOTE_SETUP_WORKSPACE_AND_RUST}
echo "=== HOST HARDWARE & CUDA ENV ==="
echo "nproc=$(nproc) CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-all}} GPU_SEL=$GPU_SEL"
nvidia-smi -i "$GPU_SEL" --query-gpu=index,name,memory.free,memory.total,driver_version --format=csv,noheader
nvcc --version 2>/dev/null | tail -n1 || true
{REMOTE_SETUP_ORT_GPU_AND_FP32}
echo "=== BUILDING RELEASE (--features mlip-ort-cuda) ==="
$RUN_PREFIX cargo build --release --features mlip-ort-cuda --bin hydrogen
echo "=== TESTING MLIP-ORT-CUDA UNIT TEST ==="
$RUN_PREFIX cargo test --lib --features mlip-ort-cuda bundled_esen_sm_onnx_evaluates_ni_slab -- --nocapture
if [ -s "$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx" ]; then
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx"
else
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm.onnx"
fi
export HYDROGEN_DFT_MAX_STRUCTURES="0"
echo "=== PROFILING GPU PHASE 1 (100 samples/class, top_k=14) ==="
nvidia-smi -i "$GPU_SEL" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 1 > /tmp/gpu_util_$$.log &
NV_PID=$!
T0=$(date +%s)
$RUN_PREFIX ./target/release/hydrogen --campaign quick --samples-per-class 100 --top-k 14 --results-dir /tmp/gpu_dry_results_$$ > /tmp/hydrogen_dry_$$.json
T1=$(date +%s)
echo "wall_s=$((T1-T0))"
kill $NV_PID 2>/dev/null || true
wait $NV_PID 2>/dev/null || true
python3 - "/tmp/hydrogen_dry_$$.json" <<'PY'
import sys, json
d = json.load(open(sys.argv[1]))
p1 = d['state']['phase1']
for k in ('elapsed_s', 'mlip_relaxed_energy_ev', 'mlip_e_act_bep_ev', 'mlip_neb_converged', 'mlip_neb_forward_barrier_ev', 'top_catalysts_count'):
    print(f"  {{k}}: {{p1.get(k)}}")
assert p1.get('mlip_relaxed_energy_ev') is not None, "ERROR: MLIP ONNX did NOT execute!"
PY
awk -F',' 'NR>1 {{gsub(/[^0-9.]/,"",$2); gsub(/[^0-9.]/,"",$4); gsub(/[^0-9.]/,"",$5); if($2+0>max) max=$2+0; if($4+0>vram) vram=$4+0; if($5+0>pwr) pwr=$5+0; count++}} END {{printf "samples=%d max_gpu_util=%.0f%% max_vram_mib=%.0f max_power_w=%.1f\n", count, max, vram, pwr}}' /tmp/gpu_util_$$.log
rm -rf /tmp/gpu_dry_results_$$ /tmp/gpu_util_$$.log /tmp/hydrogen_dry_$$.json
"#
    );
    run_remote_script_with_stdin(target, &remote_script, &tar_bytes)
}

fn run_remote_gpu_benchmark(
    target: &RemoteTarget,
    repo_root: &Path,
) -> Result<i32, String> {
    println!("[gpu-bench] Streaming hydrogen-rs snapshot to {}...", target.user_host);
    let tar_bytes = package_repo_tarball(repo_root, target.skip_models)?;
    let preamble = target.shell_preamble();
    let remote_script = format!(
        r#"set -euo pipefail
{preamble}
{REMOTE_SETUP_WORKSPACE_AND_RUST}
echo "=== GPU HOST HARDWARE & CUDA ENV ==="
echo "nproc=$(nproc) mem_gb=$(awk '/MemTotal/ {{printf "%.1f", $2/1048576}}' /proc/meminfo) CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-all}} GPU_SEL=$GPU_SEL"
lscpu | grep -E "Model name|Socket|Core|Thread" | head -n 5 || true
nvidia-smi -i "$GPU_SEL" --query-gpu=index,name,memory.free,memory.total,power.limit,clocks.max.sm,clocks.max.mem,driver_version --format=csv
python3 -c "import torch; p=torch.cuda.get_device_properties(0); print(f'torch={{torch.__version__}} cuda={{torch.version.cuda}} cudnn={{torch.backends.cudnn.version()}} sm_count={{p.multi_processor_count}} cc={{p.major}}.{{p.minor}} vram_gb={{p.total_memory/1e9:.2f}}')" 2>/dev/null || true
{REMOTE_SETUP_ORT_GPU_AND_FP32}
echo "=== BUILDING RELEASE BINARY & BENCH_PARITY (--features mlip-ort-cuda) ==="
$RUN_PREFIX cargo build --release --features mlip-ort-cuda --bin hydrogen --example bench_parity
echo "=== 1. PURE RUST KERNEL BENCHMARK (HOST CPU) ==="
$RUN_PREFIX ./target/release/examples/bench_parity
echo "=== 2. eSEN CUDA UNIT TEST VERIFICATION ==="
$RUN_PREFIX cargo test --lib --features mlip-ort-cuda bundled_esen_sm_onnx_evaluates_ni_slab -- --nocapture
if [ -s "$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx" ]; then
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm_batched.onnx"
else
  export HYDROGEN_ESEN_ONNX="$WORK_DIR/hydrogen-rs/models/esen_sm.onnx"
fi
export HYDROGEN_DFT_MAX_STRUCTURES="0"

run_stream_bench() {{
  local label="$1" streams="$2" workers="$3" samples="$4" topk="$5"
  local log="/tmp/gpu_${{label}}_$$.csv" out="/tmp/out_${{label}}_$$.json"
  rm -rf "/tmp/res_${{label}}_$$" "$log" "$out"
  nvidia-smi -i "$GPU_SEL" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.gr --format=csv,noheader,nounits -lms 500 > "$log" &
  local nv_pid=$!
  local t0 t1
  t0=$(python3 -c "import time; print(time.perf_counter())")
  HYDROGEN_ORT_STREAMS="$streams" HYDROGEN_PHASE1_WORKERS="$workers" \
    $RUN_PREFIX ./target/release/hydrogen --campaign full_14class --samples-per-class "$samples" --top-k "$topk" --results-dir "/tmp/res_${{label}}_$$" > "$out"
  t1=$(python3 -c "import time; print(time.perf_counter())")
  kill "$nv_pid" 2>/dev/null || true
  wait "$nv_pid" 2>/dev/null || true
  python3 - "$label" "$streams" "$workers" "$samples" "$topk" "$t0" "$t1" "$log" "$out" <<'PY'
import sys, json, statistics
label, streams, workers, samples, topk, t0, t1, log_path, out_path = sys.argv[1:]
wall_s = float(t1) - float(t0)
p1 = json.load(open(out_path))["state"]["phase1"]
assert p1.get("mlip_relaxed_energy_ev") is not None, f"{{label}}: MLIP did not run!"
cols = [[], [], [], [], []]
for line in open(log_path):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 6:
        try:
            for idx in range(5):
                cols[idx].append(float(parts[idx + 1]))
        except ValueError:
            pass
def stat(arr):
    if not arr: return (0.0, 0.0, 0.0)
    s = sorted(arr)
    return (statistics.mean(arr), s[int(0.95 * (len(s) - 1))], max(arr))
g, m, v, p, c = [stat(col) for col in cols]
print(
    f"[BENCH {{label}}] streams={{streams}} workers={{workers}} total_cands={{int(samples)*14}} top_k={{topk}} | "
    f"wall={{wall_s:.2f}}s phase1={{p1.get('elapsed_s',0):.2f}}s | "
    f"gpu_util avg={{g[0]:.1f}}% p95={{g[1]:.1f}}% max={{g[2]:.0f}}% | "
    f"mem_util avg={{m[0]:.1f}}% max={{m[2]:.0f}}% | vram_max={{v[2]:.0f}}MiB | "
    f"power avg={{p[0]:.1f}}W p95={{p[1]:.1f}}W max={{p[2]:.1f}}W | sm_clk_max={{c[2]:.0f}}MHz | "
    f"E_rel={{p1.get('mlip_relaxed_energy_ev'):.4f}}eV E_act={{p1.get('mlip_e_act_bep_ev'):.4f}}eV"
)
PY
  rm -rf "/tmp/res_${{label}}_$$" "$log" "$out"
}}

VRAM_MIB=$(nvidia-smi -i "$GPU_SEL" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')
MAX_SAFE_STREAMS=$(( VRAM_MIB / 5000 ))
echo "=== 3. GPU STREAM-SCALING SWEEP (14M strided, top_k=56, 120-step NEB; free_vram=${{VRAM_MIB}}MiB) ==="
run_stream_bench "s3_w4_baseline" 3 4 1000000 56
for s in 6 8 16 24 32; do
  if [ "$s" -le "$MAX_SAFE_STREAMS" ]; then
    run_stream_bench "s${{s}}_w${{s}}" "$s" "$s" 1000000 56
  fi
done
if [ "$MAX_SAFE_STREAMS" -ge 24 ]; then
  echo "=== 4. HEAVY SCALE-UP STRESS TEST (140M strided, top_k=112, 24 streams) ==="
  run_stream_bench "heavy_140m_topk112_s24" 24 24 10000000 112
fi

echo "=== 5. PARALLEL QE pw.x DFT ADSORPTION BENCHMARK (HOST CPU) ==="
{REMOTE_SETUP_QE_AND_UPFS}
export HYDROGEN_DFT_MAX_STRUCTURES="3"
export HYDROGEN_DFT_FAST_CI="0"
export HYDROGEN_DFT_ADSORPTION="1"
T0=$(python3 -c "import time; print(time.perf_counter())")
$RUN_PREFIX ./target/release/hydrogen --campaign full_14class --samples-per-class 1000000 --top-k 56 --results-dir /tmp/res_gpu_e2e_$$ > /tmp/out_gpu_e2e_$$.json
T1=$(python3 -c "import time; print(time.perf_counter())")
python3 - "$T0" "$T1" "/tmp/out_gpu_e2e_$$.json" <<'PY'
import sys, json
wall = float(sys.argv[2]) - float(sys.argv[1])
st = json.load(open(sys.argv[3]))["state"]
print(f"[GPU E2E 14M/top_k=56 + Parallel QE DFT] total_wall={{wall:.2f}}s")
for ph in ("phase1", "phase2", "phase3", "phase4", "phase5", "phase6"):
    extra = f" n_converged={{st[ph].get('n_converged')}} n_failed={{st[ph].get('n_failed')}} dft_ads={{len(st[ph].get('dft_adsorption', []))}}" if ph == "phase3" else ""
    print(f"  {{ph}}: elapsed_s={{st[ph].get('elapsed_s', 0):.3f}}s{{extra}}")
PY
rm -rf /tmp/res_gpu_e2e_$$ /tmp/out_gpu_e2e_$$.json
"#
    );
    run_remote_script_with_stdin(target, &remote_script, &tar_bytes)
}

fn main() {
    let mut dry_run = false;
    let mut include_cantera = false;
    let mut include_cudaq = false;
    let mut include_mlip = false;
    let mut production_14m = false;
    let mut production_wide = false;
    let mut production_140m = false;
    let mut gpu_dry_run = false;
    let mut gpu_bench = false;
    let mut gpu_type: Option<String> = None;
    let mut bench_vs_python: Option<String> = None;
    let mut ssh_host: Option<String> = None;
    let mut ssh_port: u16 = 22;
    let mut cuda_visible_devices: Option<String> = None;
    let mut dft_workers: Option<usize> = None;
    let mut rayon_threads: Option<usize> = None;
    let mut ort_streams: Option<usize> = None;
    let mut batch_size: Option<usize> = None;
    let mut qe_relax = false;
    let mut skip_models = false;
    let mut nice_level: Option<i32> = None;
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
            "--production-140m" => production_140m = true,
            "--qe-relax" => qe_relax = true,
            "--skip-models" => skip_models = true,
            "--gpu-dry-run" => gpu_dry_run = true,
            "--gpu-bench" => gpu_bench = true,
            "--h200-bench" => {
                gpu_bench = true;
                if gpu_type.is_none() {
                    gpu_type = Some("NVIDIA H200".to_owned());
                }
                if max_cost < 6.0 {
                    max_cost = 6.0;
                }
            }
            "--gpu-type" => {
                if let Some(v) = args.next() {
                    gpu_type = Some(v);
                }
            }
            "--ssh-host" => {
                if let Some(v) = args.next() {
                    ssh_host = Some(v);
                }
            }
            "--ssh-port" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<u16>().ok()) {
                    ssh_port = v;
                }
            }
            "--cuda-visible-devices" => {
                if let Some(v) = args.next() {
                    cuda_visible_devices = Some(v);
                }
            }
            "--dft-workers" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    dft_workers = Some(v);
                }
            }
            "--rayon-threads" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    rayon_threads = Some(v);
                }
            }
            "--ort-streams" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    ort_streams = Some(v);
                }
            }
            "--batch-size" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    batch_size = Some(v);
                }
            }
            "--nice" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<i32>().ok()) {
                    nice_level = Some(v);
                }
            }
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
                    "run_pod_ci [--dry-run] [--include-cantera] [--include-cudaq] [--include-mlip] [--production-14m] [--production-wide] [--gpu-dry-run] [--gpu-bench] [--h200-bench] [--gpu-type NAME] [--ssh-host USER@HOST] [--ssh-port PORT] [--cuda-visible-devices SPEC] [--dft-workers N] [--rayon-threads N] [--ort-streams N] [--nice N] [--max-cost-per-hr USD] [--ssh-key PATH]"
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
    let (target, ephemeral_pod): (RemoteTarget, Option<(String, String)>) =
        if let Some(host_spec) = ssh_host {
            let user_host = if host_spec.contains('@') {
                host_spec
            } else {
                format!("root@{host_spec}")
            };
            let is_root = user_host.starts_with("root@");
            if dry_run {
                println!(
                    "[remote-ci] dry-run: ssh target={user_host}:{ssh_port}, ssh_key={ssh_key}, cuda_visible_devices={cuda_visible_devices:?}, features={features:?}"
                );
                return;
            }
            (
                RemoteTarget {
                    user_host,
                    port: ssh_port,
                    ssh_key: ssh_key.clone(),
                    strict_host_key: true,
                    work_dir: if is_root { "/workspace" } else { "$HOME/hydrogen-work" }.to_owned(),
                    deps_dir: if is_root { "/opt" } else { "$HOME/hydrogen-work/deps" }.to_owned(),
                    bin_dir: if is_root { "/usr/local/bin" } else { "$HOME/hydrogen-work/bin" }.to_owned(),
                    allow_apt: is_root,
                    cuda_visible_devices,
                    dft_workers,
                    rayon_threads,
                    ort_streams,
                    batch_size,
                    qe_relax,
                    skip_models,
                    nice_level,
                },
                None,
            )
        } else {
            let api_key = match load_api_key(repo_root) {
                Ok(k) => k,
                Err(err) => {
                    eprintln!("[runpod-ci] {err}");
                    std::process::exit(1);
                }
            };
            if dry_run {
                println!(
                    "[runpod-ci] dry-run: API key resolved, ssh_key={ssh_key}, gpu_type={gpu_type:?}, max_cost=${max_cost:.2}/hr, features={features:?}"
                );
                return;
            }
            let (pod_id, ip, port) =
                match deploy_fresh_pod(&api_key, max_cost, gpu_type.as_deref(), &ssh_key) {
                    Ok(info) => info,
                    Err(err) => {
                        eprintln!("[runpod-ci] {err}");
                        std::process::exit(1);
                    }
                };
            (
                RemoteTarget {
                    user_host: format!("root@{ip}"),
                    port,
                    ssh_key: ssh_key.clone(),
                    strict_host_key: false,
                    work_dir: "/workspace".to_owned(),
                    deps_dir: "/opt".to_owned(),
                    bin_dir: "/usr/local/bin".to_owned(),
                    allow_apt: true,
                    cuda_visible_devices,
                    dft_workers,
                    rayon_threads,
                    ort_streams,
                    batch_size,
                    qe_relax,
                    skip_models,
                    nice_level,
                },
                Some((api_key, pod_id)),
            )
        };

    let started = Instant::now();
    let result = if gpu_bench {
        run_remote_gpu_benchmark(&target, repo_root)
    } else if gpu_dry_run {
        run_remote_gpu_dry_run(&target, repo_root)
    } else {
        run_remote_ci_and_campaign(
            &target,
            repo_root,
            &features,
            production_14m,
            production_wide,
            production_140m,
        )
    };
    if matches!(result, Ok(0)) && (production_14m || production_wide || production_140m) {
        let local_name = if production_140m {
            "results_pod_140m"
        } else if production_wide {
            "results_pod_wide"
        } else {
            "results_pod_14m"
        };
        let local_out = repo_root.join(local_name);
        let _ = std::fs::remove_dir_all(&local_out);
        println!("[remote-ci] Downloading {local_name} from {}...", target.user_host);
        let remote_results = if target.work_dir.starts_with("$HOME/") {
            format!("{}/hydrogen-rs/results", target.work_dir.trim_start_matches("$HOME/"))
        } else {
            format!("{}/hydrogen-rs/results", target.work_dir)
        };
        let mut scp_args = vec!["-r".to_owned()];
        scp_args.extend(target.ssh_opts("-P"));
        scp_args.push(format!("{}:{remote_results}", target.user_host));
        scp_args.push(local_out.display().to_string());
        let scp_status = Command::new("scp").args(&scp_args).status();
        if let Err(e) = scp_status {
            eprintln!("[remote-ci] scp download warning: {e}");
        }
    }
    if matches!(result, Ok(0)) {
        if let Some(py_dir) = bench_vs_python.as_deref() {
            if let Err(err) = run_remote_bench_vs_python(&target, Path::new(py_dir)) {
                eprintln!("[remote-bench] {err}");
            }
        }
    }
    if let Some((api_key, pod_id)) = ephemeral_pod {
        terminate_pod(&api_key, &pod_id);
    }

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
