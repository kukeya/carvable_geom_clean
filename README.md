# CarvableGeometry 独立求解器

这个目录包含运行所需的项目源码、刀具配置和方向表。求解入口是 `experiments/runner.py`，四类职责如下。

- `config.py` 和 `assets/` 定义物理参数、401 轴方向、Step-0 参数和终态查看器资源。物理配置指纹保留历史来源元数据，运行只读取包内资源。
- `core/` 组织种子、生长、收尾和验收。具体计算实现在 `runtime/solver/`，其中 `engine/` 提供场与几何，`growth/` 提供生长和停止判据，`input/`、`step0/`、`fogas_field_carving/`、`fogas_trilinear_finish_clean/` 提供输入、刀具和收尾逻辑。
- `runtime/` 管理设备、会话和计时。`meshing.py` 在源面和闭运算末端都用唯一边键和 FP64 交点。`runtime/solver/cg_native.py` 提供 PyTorch 算子入口。
- `native/` 包括 bindings、geometry、optix、collision、growth、step0、finishing 和 vendor。OptiX 管线和位姿缓冲在会话内复用，仅重建随物体改变的几何加速结构。`experiments/` 提供命令入口、观测器、回归和计时。

## 安装与构建

实测主机为 Linux x86-64 和 RTX 4090。准备 CPython 3.11、与 PyTorch 2.11.0+cu128 匹配的 fVDB 0.5.1+pt211.cu128、CUDA 12.8 的运行库与 NVRTC、CMake 3.22、Ninja、GCC 11、CGAL、Eigen、GMP、MPFR、TBB、OpenMP 和 OptiX SDK。版本见 [requirements.txt](requirements.txt)。PyTorch 和 fVDB 需提供相应 CUDA 版本的 wheel。自研 CUDA 计算核沿用 NVRTC 12.8 的浮点选项。OptiX 设备 PTX 使用与原构建一致的 nvcc 11.8 和 sm_89，运行时只加载已嵌入扩展的设备程序。

从本包的上一级目录执行。把 CG_PYTHON 指向已准备好的解释器，脚本只检查依赖并启动 CMake，不会更改 Python 环境。

```bash
export CG_PYTHON="$(command -v python3.11)"
bash carvable_geom_clean/experiments/build_env.sh \
  -DOPTIX_INCLUDE="$HOME/OPTIX/include" \
  -DOPTIX_NVCC=/usr/local/cuda-11.8/bin/nvcc
```

CMake 在 `build/lib/` 中生成 `libcarvable_torch.so` 和 CPU 几何库。主机布尔和距离验证工具在 `build/bin/`。只有 CMake 构建期调用 compile_cuda，它将静态翻译单元编译成机器码。运行期通过 `torch.ops.carvable_geom` 使用相同的设备程序，PyTorch 张量直接绑定存储，现有 CuPy 数组传递设备指针并沿用调用流。OptiX 主机接口也在同一动态库，继续使用原有 C ABI。自研内核不启动外部 CUDA 可执行文件。PyTorch、CuPy、fVDB、Numba 的库内行为由各自版本决定。

## 运行与验证

输入是已经在制造坐标中归一化到单位立方体内的闭合 OFF 网格。默认一单位为 30 mm。模型 ID 只用于标识输出，生产运行可指定自己的网格，不需要历史数据。每个批次名使用新的输出目录。

```bash
export CG_OUTPUT="$PWD/runs/standalone"
bash carvable_geom_clean/experiments/launch.sh runner \
  --mesh "$PWD/input.off" --model thingi10k_423069 \
  --gpu 0 --mode release --batch example --check-rounds 3
```

省略 `--check-rounds` 才会按收尾判据运行到验收。回归读取模型数据，而不读取旧实现。可设置 `CG_GOLDEN` 指向只读测试夹具，目录中每件须包含 manifest.json 及 input 下的原始网格和种子。双卡检查以两卡相同的输入为起点，分别保存 G0 和三轮快照，需为两件留出足够空间。执行前确保两张卡空闲。比对入口的 before 是以前保存的确定性版本数组根目录。

```bash
bash carvable_geom_clean/experiments/launch.sh compare_mc --batch clean01 --arm fp64
bash carvable_geom_clean/experiments/launch.sh verify_migration \
  "$BEFORE" "$PWD/refactor_workspace/deterministic_mc/clean01"
```

`tests/test_native.py` 检查设备程序、张量接口和运行时源码生成禁令。完整核验包括 `runtime/test_meshing.py` 和 `experiments/test_contract.py`。原基准快照审计另需相应的黄金档案和 SHA-256 清单。

## 第三方来源

`native/vendor/libigl` 是几何计算所需的 libigl 头文件子集，保留原始版权与 MPL 2.0 许可。raytri.c 附带源文件的公有领域声明。fVDB、OptiX SDK、CUDA 和其他外部库由构建或运行环境提供。
