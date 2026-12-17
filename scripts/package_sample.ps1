param(
    [string]$Config = "Release",
    [string]$OutputDir = "dist\SampleProductA"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$BinSrc = Join-Path $Root "build\bin\$Config"
$LibsSrc = Join-Path $Root "build\libs\$Config"
$Dest = Join-Path $Root $OutputDir

if (-not (Test-Path (Join-Path $BinSrc "CoreBootstrap.exe"))) {
    throw "Build artifacts not found at $BinSrc. Run CMake build first."
}

if (Test-Path $Dest) {
    Remove-Item -Recurse -Force $Dest
}

# Create deployment directory layout (3-tier: bin / libs / modules)
$dirs = @(
    "bin",
    "libs",
    "modules",
    "py_sdk",
    "py_modules\py_inspector",
    "py_modules\py_inferencer",
    "models",
    "manifests",
    "configs",
    "data\input_images",
    "runtime\output\images",
    "runtime\output_v2\images",
    "runtime\output_infer\images",
    "runtime\output_trt\images",
    "runtime\trt_cache",
    "runtime\logs"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Dest $d) | Out-Null
}

# 1. CoreBootstrap.exe
Copy-Item (Join-Path $BinSrc "CoreBootstrap.exe") (Join-Path $Dest "bin\CoreBootstrap.exe")

# 2. Module DLLs (C-ABI plugins only) & External Runtime DLLs (libs/)
$dlls = @("image_replay.dll", "simple_inspector.dll", "simple_inspector_v2.dll", "python_proxy.dll", "cpp_visualizer.dll", "result_saver.dll")
foreach ($dll in $dlls) {
    Copy-Item (Join-Path $BinSrc $dll) (Join-Path $Dest "modules\$dll")
}
if (Test-Path (Join-Path $BinSrc "cpp_trt_inferencer.dll")) {
    Copy-Item (Join-Path $BinSrc "cpp_trt_inferencer.dll") (Join-Path $Dest "modules\cpp_trt_inferencer.dll")
    foreach ($trtDll in @("nvinfer_10.dll", "nvonnxparser_10.dll", "nvinfer_builder_resource_10.dll", "nvinfer_plugin_10.dll")) {
        $srcTrt = Join-Path $LibsSrc $trtDll
        if (Test-Path $srcTrt) {
            Copy-Item $srcTrt (Join-Path $Dest "libs\$trtDll")
        }
    }
}

# 3. Python SDK, Modules & ONNX Model
Copy-Item (Join-Path $Root "py_sdk\worker_host.py") (Join-Path $Dest "py_sdk\worker_host.py")
Copy-Item (Join-Path $Root "py_modules\py_inspector\inspector.py") (Join-Path $Dest "py_modules\py_inspector\inspector.py")
Copy-Item (Join-Path $Root "py_modules\py_inferencer\inferencer.py") (Join-Path $Dest "py_modules\py_inferencer\inferencer.py")
$OnnxModel = Join-Path $Root "models\yolov11l_260523_latest_site_model.onnx"
if (Test-Path $OnnxModel) {
    Copy-Item $OnnxModel (Join-Path $Dest "models\yolov11l_260523_latest_site_model.onnx")
}

# 4. Sample input images
Copy-Item (Join-Path $Root "data\input_images\*.png") (Join-Path $Dest "data\input_images\")

# 5. Configs (tuned for standalone SampleProductA layout)
@"
input_dir: "data/input_images"
interval_ms: 20
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\image_replay.yaml")

@"
threshold: 80
draw_box: true
box_thickness: 3
box_color: "green"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\simple_inspector.yaml")

@"
python_exe: "python"
worker_script: "py_sdk/worker_host.py"
module_path: "py_modules/py_inspector/inspector.py"
module_config: "configs/python_proxy_inspector.yaml"
startup_timeout_ms: 5000

threshold: 80
draw_box: true
box_thickness: 3
box_color: "blue"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\python_proxy_inspector.yaml")

@"
output_dir: "runtime/output/images"
csv_path: "runtime/output/results.csv"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\result_saver.yaml")

@"
threshold: 80
draw_box: true
box_thickness: 3
box_color: "red"
draw_crosshair: true
crosshair_size: 12
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\simple_inspector_v2.yaml")

@"
output_dir: "runtime/output_v2/images"
csv_path: "runtime/output_v2/results.csv"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\result_saver_v2.yaml")

@"
python_exe: "C:/Users/Aetech/.conda/envs/env_labeling/python.exe"
worker_script: "py_sdk/worker_host.py"
module_path: "py_modules/py_inferencer/inferencer.py"
module_config: "configs/python_proxy_inferencer.yaml"
startup_timeout_ms: 30000

model_path: "models/yolov11l_260523_latest_site_model.onnx"
conf_thres: 0.25
iou_thres: 0.45
providers: ["CUDAExecutionProvider", "CPUExecutionProvider"]
gpu_device_id: 0
enable_warmup: true
fallback_on_invalid_model: false
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\python_proxy_inferencer.yaml")

@"
onnx_path: "models/yolov11l_260523_latest_site_model.onnx"
engine_path: "runtime/trt_cache/yolov11l_fp16.engine"
fp16: true
gpu_device_id: 0
conf_thres: 0.25
iou_thres: 0.45
enable_warmup: true
class_names:
  0: "PET"
  1: "PE"
  2: "PP"
  3: "PS"
  4: "Others"
  5: "Glass"
  6: "Can"
  7: "Paper"
  8: "Plastic Film"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\cpp_trt_inferencer.yaml")

@"
output_dir: "runtime/output_trt/images"
csv_path: "runtime/output_trt/results.csv"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\result_saver_trt.yaml")

@"
draw_bbox: true
draw_polygon: true
polygon_alpha: 0.28
box_thickness: 2
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\cpp_visualizer.yaml")

@"
output_dir: "runtime/output_infer/images"
csv_path: "runtime/output_infer/results.csv"
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "configs\result_saver_infer.yaml")

# 6. Deployment manifests
@"
product: SampleProductA
version: "0.1.0"
active_profile: sil

watchdog:
  poll_interval_ms: 50
  stop_timeout_ms: 500

modules:
  - id: replay
    role: source
    config: configs/image_replay.yaml
    dll_by_profile:
      sil: modules/image_replay.dll
      hil: modules/image_replay.dll

  - id: inspector
    role: processor
    config: configs/simple_inspector.yaml
    dll_by_profile:
      sil: modules/simple_inspector.dll
      hil: modules/simple_inspector.dll

  - id: saver
    role: sink
    config: configs/result_saver.yaml
    dll_by_profile:
      sil: modules/result_saver.dll
      hil: modules/result_saver.dll

pipeline_graph:
  - from: replay
    to: inspector
    queue_capacity: 8
    overflow_policy: block

  - from: inspector
    to: saver
    queue_capacity: 8
    overflow_policy: block
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "manifests\product_manifest.yaml")

@"
product: SampleProductA
version: "0.1.0"
active_profile: sil

watchdog:
  poll_interval_ms: 50
  stop_timeout_ms: 500

modules:
  - id: replay
    role: source
    config: configs/image_replay.yaml
    dll_by_profile:
      sil: modules/image_replay.dll
      hil: modules/image_replay.dll

  - id: inspector
    role: processor
    config: configs/python_proxy_inspector.yaml
    dll_by_profile:
      sil: modules/python_proxy.dll
      hil: modules/python_proxy.dll

  - id: saver
    role: sink
    config: configs/result_saver.yaml
    dll_by_profile:
      sil: modules/result_saver.dll
      hil: modules/result_saver.dll

pipeline_graph:
  - from: replay
    to: inspector
    queue_capacity: 8
    overflow_policy: block

  - from: inspector
    to: saver
    queue_capacity: 8
    overflow_policy: block
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "manifests\hybrid_manifest.yaml")

@"
product: SampleProductA
version: "0.2.0"
active_profile: sil

watchdog:
  poll_interval_ms: 50
  stop_timeout_ms: 500

modules:
  - id: replay
    role: source
    config: configs/image_replay.yaml
    dll_by_profile:
      sil: modules/image_replay.dll
      hil: modules/image_replay.dll

  - id: inspector
    role: processor
    config: configs/simple_inspector_v2.yaml
    dll_by_profile:
      sil: modules/simple_inspector_v2.dll
      hil: modules/simple_inspector_v2.dll

  - id: saver
    role: sink
    config: configs/result_saver_v2.yaml
    dll_by_profile:
      sil: modules/result_saver.dll
      hil: modules/result_saver.dll

pipeline_graph:
  - from: replay
    to: inspector
    queue_capacity: 8
    overflow_policy: block

  - from: inspector
    to: saver
    queue_capacity: 8
    overflow_policy: block
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "manifests\product_manifest_v2.yaml")

@"
product: SampleProductA
version: "0.1.0"
active_profile: sil

watchdog:
  poll_interval_ms: 50
  stop_timeout_ms: 500

modules:
  - id: replay
    role: source
    config: configs/image_replay.yaml
    dll_by_profile:
      sil: modules/image_replay.dll
      hil: modules/image_replay.dll

  - id: inferencer
    role: processor
    config: configs/python_proxy_inferencer.yaml
    dll_by_profile:
      sil: modules/python_proxy.dll
      hil: modules/python_proxy.dll

  - id: visualizer
    role: processor
    config: configs/cpp_visualizer.yaml
    dll_by_profile:
      sil: modules/cpp_visualizer.dll
      hil: modules/cpp_visualizer.dll

  - id: saver
    role: sink
    config: configs/result_saver_infer.yaml
    dll_by_profile:
      sil: modules/result_saver.dll
      hil: modules/result_saver.dll

pipeline_graph:
  - from: replay
    to: inferencer
    queue_capacity: 8
    overflow_policy: block

  - from: inferencer
    to: visualizer
    queue_capacity: 8
    overflow_policy: block

  - from: visualizer
    to: saver
    queue_capacity: 8
    overflow_policy: block
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "manifests\infer_viz_manifest.yaml")

Copy-Item (Join-Path $Dest "manifests\infer_viz_manifest.yaml") (Join-Path $Dest "manifests\inference_manifest.yaml")

@"
product: SampleProductA
version: "0.1.0"
active_profile: sil

watchdog:
  poll_interval_ms: 50
  stop_timeout_ms: 500

modules:
  - id: replay
    role: source
    config: configs/image_replay.yaml
    dll_by_profile:
      sil: modules/image_replay.dll
      hil: modules/image_replay.dll

  - id: inferencer
    role: processor
    config: configs/cpp_trt_inferencer.yaml
    dll_by_profile:
      sil: modules/cpp_trt_inferencer.dll
      hil: modules/cpp_trt_inferencer.dll

  - id: visualizer
    role: processor
    config: configs/cpp_visualizer.yaml
    dll_by_profile:
      sil: modules/cpp_visualizer.dll
      hil: modules/cpp_visualizer.dll

  - id: saver
    role: sink
    config: configs/result_saver_trt.yaml
    dll_by_profile:
      sil: modules/result_saver.dll
      hil: modules/result_saver.dll

pipeline_graph:
  - from: replay
    to: inferencer
    queue_capacity: 8
    overflow_policy: block

  - from: inferencer
    to: visualizer
    queue_capacity: 8
    overflow_policy: block

  - from: visualizer
    to: saver
    queue_capacity: 8
    overflow_policy: block
"@ | Set-Content -Encoding UTF8 (Join-Path $Dest "manifests\inference_cpp_trt_manifest.yaml")

# 7. Deployment README
@'
# SampleProductA (ProtoA Deployment Package)

## Directory Separation (3-Tier)
- `bin/`     : `CoreBootstrap.exe` (executable host only)
- `libs/`    : Shared 3rd-party runtime DLLs (TensorRT 10.8)
- `modules/` : ProtoA C-ABI plugin DLLs (`core_create_module` single-export)

## Run C++ Pipeline (v1 - green bbox)
```powershell
.\bin\CoreBootstrap.exe --manifest manifests\product_manifest.yaml --profile sil
```

## Run C++ Pipeline (v2 - red bbox + center crosshair)
```powershell
.\bin\CoreBootstrap.exe --manifest manifests\product_manifest_v2.yaml --profile sil
```

## Run C++ <-> Python Hybrid Pipeline (blue bbox)
```powershell
.\bin\CoreBootstrap.exe --manifest manifests\hybrid_manifest.yaml --profile sil
```

## Run 4-Stage YOLO11-seg Inference (Phase 1: Python ORT GPU)
```powershell
.\bin\CoreBootstrap.exe --manifest manifests\inference_manifest.yaml --profile sil
```

## Run 4-Stage YOLO11-seg Inference (Phase 2: C++ TensorRT FP16)
```powershell
.\bin\CoreBootstrap.exe --manifest manifests\inference_cpp_trt_manifest.yaml --profile sil
```

## Outputs
- v1:        `runtime/output/images/proc_*.png` + `runtime/output/results.csv`
- v2:        `runtime/output_v2/images/proc_*.png` + `runtime/output_v2/results.csv`
- infer_viz: `runtime/output_infer/images/proc_*.png` + `runtime/output_infer/results.csv`
- trt_cpp:   `runtime/output_trt/images/proc_*.png` + `runtime/output_trt/results.csv`
'@ | Set-Content -Encoding UTF8 (Join-Path $Dest "README.md")

Write-Output "Packaged SampleProductA at: $Dest"
