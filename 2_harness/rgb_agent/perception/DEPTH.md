# 从多视角 RGB 估计米制深度

从工程根目录运行。已准备的 `.venv-da3` 独立安装增量依赖，沿用现有 Python 3.11、PyTorch 2.7.0+cu128 和 torchvision 0.22.0。模型只在 CUDA 上推理，运行时直接加载本地文件。上游提示缺少 gsplat 仅涉及可选的三维渲染。

```bash
OMP_NUM_THREADS=2 .venv-da3/bin/python 2_harness/rgb_agent/perception/depth.py \
  --input cameras.npz --output depths.npz
```

| NPZ 字段 | 形状 | 含义 |
|---|---|---|
| `images` | V×H×W×3 | 同时刻、已去畸变的 uint8 RGB，至少两个不同光心，视野应有重叠 |
| `K` | V×3×3 | 原图像素内参，零斜切，正焦距 |
| `world_to_optical` | V×4×4 | 世界坐标到相机坐标的刚体变换，平移单位为米。相机 X 向右、Y 向下、Z 向前 |
| 输出 `depth_m` | V×H×W | float32 光轴 Z，单位为米。非正、非有限和模型标记的天空像素为 NaN |

在同一进程中可重复调用 `MetricDepth().predict(images, K, world_to_optical)`，保留实例即可复用权重。按原视角顺序输出，用 `Z * inv(K) @ [u,v,1]` 反投影至光学坐标系。

```mermaid
flowchart TD
    A[同步 RGB 与标定] --> B[按主点补边并调整内参]
    B --> C[DA3-BASE 条件推理]
    C --> D{相机中心是否共线}
    D -->|否| E[上游 Umeyama 相似变换对齐]
    D -->|是或双目| F[已知基线与预测基线之比的中位数]
    E --> G[标记无效深度并恢复原图尺寸]
    F --> G
```

[上游 API](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/docs/API.md) 使用 `align_to_input_ext_scale=True`。双目或光心共线时完整的相似变换不唯一，适配层只估计尺度。单目和零基线输入会报错。主点通过整数补边居中，舍入误差至多半像素。使用长边 504 的等比缩放和最近邻恢复，避免在遮挡边缘混合深度。

**精度限制**　输入基线决定米制尺度，模型仍会产生绝对深度偏差。三目随机纹理平面测试中，实际距离为 1.00 米，三个视角的预测中位数约为 1.31、1.34 和 1.32 米。该例只验证接口与尺度响应，不能据此校准其他场景。小基线、低重叠、弱纹理和遮挡均可能影响结果。

## 重建环境

以下命令使用本机已有的 RoboDojo Python 环境提供 torch、torchvision、numpy、OpenCV、safetensors、huggingface_hub、omegaconf、einops、trimesh、Pillow、imageio、plyfile 等依赖。所有新增软件包均安装到独立环境。

```bash
conda run -n RoboDojo python -m venv --system-site-packages --without-pip .venv-da3
uv pip install --python .venv-da3/bin/python --no-deps \
  evo==1.31.1 addict==2.4.0 jaxtyping==0.3.3 wadler-lindig==0.1.7 \
  termcolor==3.1.0 colorama==0.4.6 moviepy==1.0.3 pycolmap==3.12.6 \
  decorator==4.4.2 chardet==5.2.0 pillow-heif==1.1.1
```

[官方代码](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) 和 [DA3-BASE 权重](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) 均为 Apache-2.0。已有文件时无需下载。若需恢复，可从根目录执行以下命令。当前权重通过 hf-mirror.com 获取并核验 SHA-256，上游代码文件依据 GitHub 树中的 Git blob 哈希核验。

```bash
set -eo pipefail
src=5_references/Depth-Anything-3
model=1_models/DA3-BASE
mkdir -p "$src" "$model"
rev=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
curl -fsSL "https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/$rev" |
  tar xz -C "$src" --strip-components=1 --wildcards \
    --exclude='*/app/*' --exclude='*/services/*' --exclude='*/bench/*' --exclude='*/cli.py' \
    '*/src/depth_anything_3/*' '*/LICENSE' '*/pyproject.toml' '*/docs/API.md'
rev=f4a6c9b3c95e41c82048423d3493a81ec3fa810e
for file in config.json model.safetensors; do
  curl -fsSL "https://huggingface.co/depth-anything/DA3-BASE/resolve/$rev/$file" -o "$model/$file"
done
echo "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5  $model/model.safetensors" | sha256sum -c -
```

## 验证

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TEST_DA3_GPU=1 OMP_NUM_THREADS=2 \
  .venv-da3/bin/python -m pytest -q tests/test_rgb_depth.py
```

测试只使用程序生成的平面图像。覆盖标定检查、补边、双目尺度恢复、真实 GPU 前向计算，以及三相机基线加倍后深度随之加倍。
